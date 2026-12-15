# 09 — Glossary, Symbols & References

Terminology used across this documentation set, the symbol conventions, and the cited literature.

**Related:** [README](README.md) for the document index and the reference configuration.

---

## Table of contents

1. [Glossary](#1-glossary)
2. [Symbol table](#2-symbol-table)
3. [Notation conventions](#3-notation-conventions)
4. [Precision quick-reference](#4-precision-quick-reference)
5. [Formula reference](#5-formula-reference)
6. [Acronyms](#6-acronyms)
7. [References cited in the manuscript](#7-references-cited-in-the-manuscript)
8. [Further reading by topic](#8-further-reading-by-topic)
9. [Document cross-reference index](#9-document-cross-reference-index)

---

## 1. Glossary

Entries are alphabetical. Each gives a plain definition followed by the MoMQGE-specific meaning where
they differ.

> **v2 marking.** Entries and tables added for the proposed **MoMQGE-LP (v2)** architecture are
> suffixed **`(v2)`** and are marked **PROPOSED**. They describe a design that is **not implemented**
> and has **no results**. All unmarked entries describe v1, which is the reference implementation and
> the **Baseline**. Source: [`010-update_arch.md`](010-update_arch.md).

### A

**Abs-mean scale** — A quantization scale set to the mean absolute value of a weight tensor,
`alpha = mean(|W|)`, rather than its maximum. Used by MoMQGE's ternary quantizer. Abs-max would drive
nearly all weights to zero; abs-mean is what makes three-level quantization viable.
→ [04 §8.1](04-mixed-precision-and-quantization.md#81-ternary-weight-quantizer)

**Active parameters** — The subset of a model's parameters used to process one token. In an MoE, this
is the shared parameters plus `k` experts, not the full expert pool. Distinct from *resident*
parameters, all of which must be stored.
→ [01 §10.6](01-architecture-overview.md#106-active-per-token-parameters)

**Activation checkpointing** — Discarding intermediate activations and recomputing them during the
backward pass. Trades ~33% more compute for a large reduction in activation memory.
→ [07 §4.5](07-scaling-and-parallelism.md#45-activation-checkpointing)

**AdamW** — Adam with decoupled weight decay: the decay term is applied directly to the parameters
rather than added to the gradient before adaptive scaling. MoMQGE's specified optimizer, with FP32
latent master weights.
→ [03 §6.3](03-training-pipeline.md#63-adamw-decoupled-weight-decay)

**All-reduce** — A collective operation in which every device contributes a tensor and every device
receives the reduced (summed or averaged) result. Ring all-reduce moves `2M(D-1)/D` bytes per device,
independent of device count in the limit.
→ [07 §3.3](07-scaling-and-parallelism.md#33-ring-all-reduce)

**All-to-all** — A collective in which every device sends distinct data to every other device. Used by
expert parallelism to move tokens to the devices holding their selected experts. Its latency term
scales as `D(D-1)`, which makes it expensive at high degrees with small messages.
→ [07 §7.2](07-scaling-and-parallelism.md#72-the-all-to-all)

**Autoregressive** — A generation process in which each token is produced conditioned on all previously
produced tokens. Language models are autoregressive; the causal mask enforces this during training.
→ [06 §5](06-inference-and-decoding.md#5-the-autoregressive-decode-loop)

**Auxiliary loss** — A loss term added to the primary objective to encourage a property that the
primary loss does not enforce. MoMQGE's load-balancing loss is auxiliary: it prevents expert collapse
without changing what the model is trained to predict.
→ [05 §6](05-mixture-of-experts.md#6-load-balancing-the-auxiliary-loss)

**Autocast** — Framework machinery that casts operation inputs to a preferred dtype (typically FP16 or
BF16) based on an op-category table, without changing stored parameter dtypes.
→ [04 §5](04-mixed-precision-and-quantization.md#5-autocast-policy)

### B

**Beam search** — A decoding strategy maintaining `B_beam` candidate sequences, expanding all of them
each step and retaining the highest-scoring. Approximates the most-likely sequence rather than sampling
from the distribution. Costs `B_beam ×` decode compute and KV cache.
→ [06 §7](06-inference-and-decoding.md#7-beam-search)

**BF16 (bfloat16)** — A 16-bit format with 1 sign, 8 exponent, and 7 mantissa bits. Same dynamic range
as FP32, lower precision. Generally does not require loss scaling. Not used by MoMQGE, which specifies
FP16.
→ [04 §2.3](04-mixed-precision-and-quantization.md#23-the-fp16-vs-bf16-decision)

**Bit accounting** — The practice of stating which convention a bits-per-weight figure uses:
information-theoretic (`log2(3) ≈ 1.585` for ternary), physical packed (2 bits for INT2), or
arithmetic-native (whatever the kernel loads). The three are different quantities and must never be
interchanged.
→ [04 §9.1](04-mixed-precision-and-quantization.md#91-three-different-numbers-that-all-get-called-bits-per-weight)

**BitNet b1.58** — A line of work demonstrating native ternary language models at billion-parameter
scale, where every weight is in `{-1, 0, +1}`. The `1.58` refers to `log2(3)`. Manuscript reference
[6]. Motivates MoMQGE's ternary expert representation.
→ [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**Bits per byte (BPB)** — A tokenizer-independent language-model metric:
`(L_val × n_tokens) / (n_bytes × ln 2)`. Unlike perplexity, it is comparable across tokenizers.
→ [08 §2.2](08-evaluation.md#22-perplexity)

**BPE (Byte-Pair Encoding)** — A subword tokenization algorithm that greedily merges the most frequent
adjacent symbol pair until the vocabulary reaches a target size. Byte-level BPE uses the 256 byte
values as its base alphabet, so it can encode any input with no unknown-token fallback.
→ [02 §3](02-tokenization-and-embeddings.md#3-byte-pair-encoding-bpe)

**Bubble (pipeline)** — The idle time in pipeline parallelism during which some stages have no work.
Fraction `(t-1)/(t-1+m)` for `t` stages and `m` micro-batches.
→ [07 §6.2](07-scaling-and-parallelism.md#62-the-bubble)

**ButterflyMoE** — A design that derives expert-specific transformations from a shared ternary
substrate, giving sub-linear memory growth in expert count. Manuscript reference [5]. A possible future
direction for MoMQGE, deliberately not part of the prototype, which uses independently parameterized
experts.
→ [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

### C

**Capacity factor** — A bound `C` on how many tokens an expert may process, as a multiple of its fair
share `N·k/E`. Tokens beyond capacity are dropped. MoMQGE's baseline specifies **no** capacity factor
and no token dropping.
→ [05 §5](05-mixture-of-experts.md#5-expert-capacity-and-token-dropping)

**Causal mask** — A `T × T` additive mask with `0` on and below the diagonal and `-inf` above, applied
to attention scores before softmax. Prevents a position from attending to later positions.
→ [01 §6](01-architecture-overview.md#6-causal-masking)

**Conditional computation** — The general principle that different inputs execute different parts of a
model. MoE is the dominant instance: the router selects which experts run.
→ [05 §1](05-mixture-of-experts.md#1-conditional-computation-the-idea)

**Continuous batching** — A serving technique in which the batch is treated as a pool of slots: a
request that finishes is retired immediately and a waiting request is admitted, rather than waiting for
the whole batch. Raises throughput substantially and benefits MoE by increasing tokens-per-expert.
→ [06 §10.2](06-inference-and-decoding.md#102-continuous-batching-iteration-level-scheduling)

**Cosine decay** — A learning-rate schedule in which the rate falls from its peak to a minimum along a
half-cosine curve. MoMQGE uses warmup followed by cosine decay.
→ [03 §7.2](03-training-pipeline.md#72-the-schedule-the-spec-names)

**Cross-entropy** — The causal language-modeling loss:
`CE(z, y) = logsumexp(z) − z_y`. Must be computed in the `logsumexp` form and accumulated in FP32.
→ [03 §5.2](03-training-pipeline.md#52-cross-entropy)

### D

**Data parallelism (DP)** — Replicating the full model across devices, splitting the batch, and
all-reducing gradients. Solves throughput, not model size.
→ [07 §3](07-scaling-and-parallelism.md#3-data-parallelism)

**Decode phase** — The generation phase in which one token is produced per forward pass against the KV
cache. Memory-bandwidth bound. Contrasted with prefill.
→ [06 §2.2](06-inference-and-decoding.md#22-decode)

**Dense model** — A model in which every parameter is used for every token. The opposite of sparse /
conditional computation. MoMQGE's attention is dense (shared); its feed-forward is sparse (routed).

**Dispatch** — The operation of gathering tokens to their selected experts, running the experts, and
scattering results back. Strategies range from a simple Python loop (MoMQGE's reference) to grouped
GEMM to all-to-all expert parallelism.
→ [05 §8](05-mixture-of-experts.md#8-dispatch-from-routing-decisions-to-expert-execution)

**DPA-MoE** — A framework allocating variable-precision chunks to already-routed experts according to
live routing signals. Manuscript reference [4]. Dynamic at runtime, unlike MoMQGE's static assignment.
→ [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**DynaExq** — A system treating expert precision as a runtime resource, promoting or demoting expert
representations by hotness under a memory budget. Manuscript reference [3].
→ [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**Differentiable relaxation (v2)** — *PROPOSED.* Replacing a discrete choice with a softmax over the
choices so gradients can reach the selection parameters. MoMQGE-LP relaxes the per-expert precision
choice: `P(b|e) = softmax(alpha_e / tau)`, and the effective weight is the probability-weighted
mixture of the quantized branches. The relaxation is a **research device**, not an executable
representation — the mixture is a dense FP tensor in no level set, and it cannot be packed.
→ [04 §14.5](04-mixed-precision-and-quantization.md#145-learnableprecision-the-soft-mixture)

### E

**Expert** — One feed-forward network within an MoE layer. In MoMQGE every expert is a three-projection
SwiGLU with `d_ff = 512` and no biases, identical in topology across both precision groups.
→ [01 §8.2](01-architecture-overview.md#82-gated-linear-units-and-swiglu)

**Expert collapse** — The failure mode in which one expert receives nearly all traffic and the rest
receive no gradient and die. Driven by rich-get-richer feedback. Prevented (not eliminated) by the
auxiliary load-balancing loss.
→ [05 §6.1](05-mixture-of-experts.md#61-the-failure-it-prevents)

**Expert parallelism (EP)** — Sharding whole experts across devices, with all-to-all collectives to
move tokens to the devices holding their selected experts. Under MoMQGE's heterogeneous precision, EP
sharding must be balanced by *bytes*, not by expert count.
→ [07 §7](07-scaling-and-parallelism.md#7-expert-parallelism--the-moe-axis)

**Expected precision cost (v2)** — *PROPOSED.* `B_e = sum_b P(b|e) * c_b`, the probability-weighted
cost of expert `e`'s precision distribution under a cost vector `c`. Two cost vectors exist and MUST
both be reported: theoretical `[1.585, 2, 4, 8]` and physical `[2, 2, 4, 8]`. Note that the two
disagree about `ternary` but **not** about `int2`, which is why a single-convention report cannot
distinguish an all-`ternary` pool from an all-`int2` pool.
→ [04 §14.7](04-mixed-precision-and-quantization.md#147-bit-accounting-for-four-precision-choices)

### F

**Fake quantization** — Also *simulated* or *pseudo* quantization. The forward pass consumes
quantize-then-dequantize values so rounding error is present, but tensors remain floating point and
latent FP32 weights stay resident. Provides **no memory reduction and no speedup**. It measures quality
under quantization, nothing else.
→ [04 §7.1](04-mixed-precision-and-quantization.md#71-fake-quantization-defined)

**Flash attention** — An IO-aware attention kernel that tiles the computation so the `T × T` score
matrix never materializes in high-bandwidth memory. Mathematically identical to standard attention;
reduces activation memory from `O(T²)` to `O(T)`.

**FSDP (Fully Sharded Data Parallel)** — ZeRO stage 3: parameters, gradients, and optimizer states are
all sharded across devices and gathered on demand. Reduces model-state memory to `14P/D` at ~1.5× the
communication of plain data parallelism.
→ [07 §4](07-scaling-and-parallelism.md#4-zero-and-fsdp-sharded-data-parallelism)

### G

**Gate weights** — The renormalized softmax probabilities assigned to the selected experts, `g`. MoMQGE
renormalizes so the selected gates sum to 1, making the MoE output a proper convex combination
independent of router confidence.
→ [05 §4.2](05-mixture-of-experts.md#42-why-renormalize)

**Global batch** — The number of sequences (or tokens) contributing to one optimizer step, across all
devices and gradient-accumulation steps. The only batch notion comparable across runs.
→ [03 §4.2](03-training-pipeline.md#42-batch-size-three-different-notions)

**Global router** — A single router scoring the entire expert inventory, so top-k selection is over all
experts jointly. MoMQGE's router is global over all 10 experts and is **precision-blind** — nothing
tells it which experts are INT8 and which are ternary.
→ [05 §2.3](05-mixture-of-experts.md#23-the-structural-novelty)

**Gradient accumulation** — Running several micro-batches and summing their gradients before one
optimizer step, to reach a global batch that does not fit in memory. The loss must be divided by the
accumulation count and clipping applied once, at the end.
→ [03 §4.3](03-training-pipeline.md#43-gradient-accumulation)

**Grouped GEMM** — A kernel executing a list of matrix multiplications with differing row counts in a
single launch. Essential for efficient MoE dispatch, and complicated by MoMQGE's mixed precision, which
requires two grouped GEMMs with different accumulation dtypes.
→ [05 §8.4](05-mixture-of-experts.md#84-strategy-3-grouped--batched-gemm)

**GQA (Grouped-Query Attention)** — An attention variant in which fewer K/V heads than Q heads are
used, with groups of query heads sharing a key/value head. Reduces KV-cache memory by the sharing
factor. Not in MoMQGE's baseline; a natural later optimization.
→ [01 §5.3](01-architecture-overview.md#53-common-variants-worth-knowing)

### H

**Head dimension** — `d_model / n_heads`. For MoMQGE, `256 / 4 = 64`. The scale factor in attention is
`1/sqrt(head_dim)`.

**Hard precision selection (v2)** — *PROPOSED.* Replacing the soft mixture with a single committed
precision per expert: `b*(e) = argmax_b P(b|e)`, `W_eff,e = Q_{b*(e)}(W_e)`. This is Stage 4 of the v2
training schedule and is the **only** checkpoint form with an inference story. The `argmax` tie-break
rule MUST be deterministic and recorded. A model MUST be re-evaluated after hard selection with the
actual quantization path; a Stage-3 checkpoint is a research artifact, not a result.
→ [04 §14.6](04-mixed-precision-and-quantization.md#146-hard-precision-selection-stage-4)

**Heterogeneous expert pool (v2)** — *PROPOSED.* An expert inventory in which each expert may hold a
different precision, decided by learning rather than by index. In v1 the pool is heterogeneous by
construction (experts 0–1 INT8, 2–9 ternary); in v2 the heterogeneity is an *outcome*. Consequence:
model size is no longer an architectural constant but a learned result, and any size figure MUST state
which allocation it reflects.
→ [01 §13.2](01-architecture-overview.md#132-two-independent-decisions)

### I

**INT8 quantization** — Mapping values to signed 8-bit integers with a floating-point scale. MoMQGE uses
symmetric per-output-channel scaling for weights (range `[-127, 127]`) and symmetric per-token scaling
for activations (range `[-128, 127]`).
→ [04 §8.2–8.3](04-mixed-precision-and-quantization.md#82-int8-weight-quantizer)

**INT2 packing** — A fixed-width container storing each ternary symbol in 2 bits. The *physical*
storage cost of ternary weights, as distinct from the 1.585-bit information-theoretic rate. Four
symbols per byte; alignment must be verified for actual tensor shapes.
→ [04 §9.1](04-mixed-precision-and-quantization.md#91-three-different-numbers-that-all-get-called-bits-per-weight)

### K

**KV cache** — Stored key and value tensors for all previously generated positions, so that each decode
step computes attention against the cache instead of recomputing K and V. Converts generation from
`O(T²)` weight reads to `O(T)`. At MoMQGE's shape the cache is 1,024 bytes per token per layer, and at
batch 32 exceeds the entire serialized model weight footprint.
→ [06 §3–4](06-inference-and-decoding.md#3-the-kv-cache)

### L

**Learnable Precision Controller (v2)** — *PROPOSED.* The v2 component that decides each expert's
quantization level. It is deliberately **not a network**: exactly four learnable logits per expert,
`alpha_e ∈ R^4`, with `P(b|e) = softmax(alpha_e / tau)` over
`{ternary, int2, int4, int8}`. At `E = 10` that is `40` parameters (`160 B` FP32) — negligible in
bytes, and the reason it must still appear in the accounting is auditability, not size. Gradient
reaches `alpha_e` only through `P(b|e)`, scaled by `1/tau`.
→ [04 §14.5](04-mixed-precision-and-quantization.md#145-learnableprecision-the-soft-mixture),
[01 §13.4](01-architecture-overview.md#134-parameter-count-deltas-derivable)

**Load balancing** — Any mechanism encouraging even expert utilization. MoMQGE uses the Switch-style
auxiliary loss `E · Σ frac_e · prob_e`, differentiable through `prob_e` and modulated by the realized
`frac_e`, so it penalizes winners rather than losers.
→ [05 §6](05-mixture-of-experts.md#6-load-balancing-the-auxiliary-loss)

**Logsumexp** — The numerically stable computation
`m + log(Σ exp(z_i − m))` with `m = max(z)`. Required for cross-entropy and for any softmax computed
outside a fused kernel.
→ [01 §11.2](01-architecture-overview.md#112-cross-entropy)

**Loss scaling** — Multiplying the loss by a factor `S` before the backward pass so that small FP16
gradients are shifted out of the underflow region, then dividing the gradients by `S` after casting to
FP32. Dynamic loss scaling adapts `S` by halving on overflow and doubling after a growth interval.
Required because MoMQGE specifies FP16 rather than BF16.
→ [04 §4](04-mixed-precision-and-quantization.md#4-loss-scaling)

### M

**Master weights** — The FP32 copy of parameters that the optimizer updates. Necessary because an
AdamW update is often smaller than the FP16 spacing near the weight's magnitude and would otherwise be
silently discarded (*swamping*).
→ [04 §3.1](04-mixed-precision-and-quantization.md#31-the-canonical-recipe)

**McNemar's test** — A paired test on binary outcomes using only the discordant pairs. The right test
for comparing exact-match accuracy across variants evaluated on the same instances, and far more
powerful at small seed counts than a seed-level t-test.
→ [08 §6.3](08-evaluation.md#63-comparing-variants)

**Micro-batch** — The sequences processed in one forward pass on one device. A component of the global
batch.

**MLP router (v2)** — *PROPOSED.* The v2 replacement for v1's single linear router projection: an
independent classifier `d -> 256 -> 128 -> E` with GELU activations, returning **logits** (not
probabilities) so that top-K and the z-loss can consume them. At `d = 256`, `E = 10` it is `99,978`
parameters per layer, `399,912` total — **39.05x** the v1 router's `10,240`, and `0.779 MB` more
serialized. This invalidates v1's "the router is essentially free" argument: the router is dense and
always active, so the cost is paid on every decode step.
→ [05 §13.1](05-mixture-of-experts.md#131-the-mlp-router),
[01 §13.4](01-architecture-overview.md#134-parameter-count-deltas-derivable)

**Mixed-precision MoE (MxMoE)** — Work studying mixed-precision quantization for MoE from algorithmic
and systems perspectives, deriving precision assignments from quantization sensitivity and activation
frequency, and building mixed-precision GroupGEMM. Manuscript reference [2]. Where MxMoE *derives*
precision, MoMQGE *fixes* it a priori and tests whether the fixed choice helps.
→ [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**MoE (Mixture-of-Experts)** — A layer containing `E` expert networks plus a router selecting `k` per
token. Buys parameter capacity at the cost of resident memory, since all experts must be stored even
though only `k` execute.
→ [05 §1](05-mixture-of-experts.md#1-conditional-computation-the-idea)

**MoMQGE** — *Mixture of Mixed-Quantized Gated Experts.* The architecture specified by this project:
per layer, 2 INT8 SwiGLU experts and 8 ternary SwiGLU experts under a single global FP16 top-2 router,
with INT8 embedding and attention projections, FP16 aggregation, and an untied FP16 LM head. A
*proposed* design whose hypotheses are untested. Unqualified, the name means the **v1** baseline; the
learnable-precision successor is **MoMQGE-LP** immediately below.
→ [README §3](README.md#3-the-momqge-reference-configuration)

**MoMQGE-LP (v2)** — *PROPOSED.* "Learnable-Precision Mixture of Mixed-Quantized Gated Experts." The v2
architecture: the same backbone and expert topology as MoMQGE, with the fixed `2 INT8 + 8 ternary` split
replaced by a **per-expert learned precision** in `{ternary, int2, int4, int8}`, and the linear router
replaced by an **MLP classifier**. Routing and precision selection are **independent** decisions: the
router picks experts per token, the controller picks precision per expert at model level. Implemented in
a separate branch; the v1 model is retained as the **Baseline**.
→ [01 §13](01-architecture-overview.md#13-v2-momqge-lp-learnable-precision-heterogeneous-moe-proposed)

**MoTE (Mixture of Ternary Experts)** — Work up-cycling a dense checkpoint, retaining the pretrained
FFN as a shared expert, and training ternary routed experts. Manuscript reference [1]. The closest
precedent; differs from MoMQGE in that its high-precision component is a *shared* expert every token
uses, whereas MoMQGE's INT8 experts are *routed* and must be selected.
→ [05 §10.2](05-mixture-of-experts.md#102-the-most-important-contrast-motes-shared-expert)

### N

**Non-inferiority** — A test design in which the goal is to show a new condition is *not worse* than a
reference by more than a pre-specified margin. MoMQGE's Condition 2 — general loss within the best
baseline's seed-level spread — is a non-inferiority test.
→ [08 §9.1](08-evaluation.md#91-the-rule)

### O

**Outlier channels** — Activation dimensions with systematically larger magnitude than the rest, which
stretch a min-max quantization scale and destroy resolution for all other values. A known issue in LLM
activation quantization that MoMQGE's min-max scales do not address.
→ [04 §6.5](04-mixed-precision-and-quantization.md#65-clipping-vs-min-max-scaling)

### P

**Paged attention** — KV-cache management that allocates the cache in fixed-size blocks with a
per-sequence block table, eliminating fragmentation and enabling prefix sharing across beams.
→ [06 §10.3](06-inference-and-decoding.md#103-paged-attention)

**Perplexity (PPL)** — `exp(L_val)`. A monotone transform of validation loss; not comparable across
tokenizers.
→ [08 §2.2](08-evaluation.md#22-perplexity)

**Pipeline parallelism (PP)** — Splitting the model by layer across devices, with activations flowing
forward and gradients back. Light communication, but subject to the bubble. Not useful at MoMQGE's
`L = 4`.
→ [07 §6](07-scaling-and-parallelism.md#6-pipeline-parallelism)

**Precise group** — MoMQGE's 2 INT8 routed experts per layer. Contrasted with the *capacity group*
(the 8 ternary experts). Subject to starvation and overload, both of which must be monitored.
→ [05 §7](05-mixture-of-experts.md#7-precise-group-starvation-the-momqge-specific-risk)

**Precision budget loss (v2)** — *PROPOSED.* `L_budget = (sum_e u_e * B_e - B_target)^2`, penalizing
the expected precision cost of the pool against a target. The utilization weight `u_e` is
**ambiguous in the proposal**: the per-slot reading (`u_e = frac_e`, `B_target` per slot) and the pool
reading (`u_e = 1`, `B_target` in pool units) differ by **~60x** in loss magnitude at uniform
initialization (`0.803` vs `48.48`). Gradient flows only through `P(b|e)`; `frac_e` is a discrete count
with no gradient, so under the per-slot reading the loss can be reduced by *starving* expensive
experts — a collapse route the proposal does not list. The pool reading is recommended, because it is
anchored to the existing bit-budget convention (`B_target = 32` then means exactly "match the v1
physical pool budget").
→ [03 §14.5](03-training-pipeline.md#145-the-precision-budget-loss-and-the-u_e-ambiguity)

**Precision collapse (v2)** — *PROPOSED.* The failure mode in which every expert selects the highest
precision (`int8`), because it is the most accurate and nothing penalizes the cost strongly enough.
Named as risk 1 in the proposal. It is **silent**: precision entropy falls, validation loss stays good,
and only the pool budget reveals it. At `E = 10` an all-`int8` pool costs `80` physical bit-units
against the Baseline's `32` — 2.5x.
→ [08 §16.10](08-evaluation.md#1610-new-threats-to-validity)

**Precision entropy (v2)** — *PROPOSED.* `H_e = -sum_b P(b|e) log P(b|e)` over the 4 precision choices;
maximum `ln 4 = 1.386`. A measure of how *decided* the controller is. It is **not** router entropy
(`ln 10 = 2.303`) and the two MUST NOT share an axis or be compared numerically — different random
variables, different support sizes. Low precision entropy means "decided", not "decided well":
precision collapse also produces low entropy. MUST be logged from the first step of Stage 3, because a
saturation event is invisible in an end-of-training value.
→ [08 §16.3](08-evaluation.md#163-precision-entropy)

**Prefill phase** — Processing the full prompt in one parallel forward pass, populating the KV cache.
Compute-bound. Contrasted with decode.
→ [06 §2.1](06-inference-and-decoding.md#21-prefill)

**Pre-norm** — A block structure applying normalization before each sublayer, with the residual added
afterward: `h + Sublayer(Norm(h))`. More trainable at depth than post-norm; requires a final norm
before the output head. MoMQGE's structure.
→ [01 §3.4](01-architecture-overview.md#34-pre-norm-vs-post-norm)

**Pre-registration** — Fixing hypotheses, metrics, decision rules, and analysis plans before collecting
data. Manuscript §8.3 is explicitly a pre-registered decision rule.
→ [08 §6.5](08-evaluation.md#65-pre-registration-discipline)

### Q

**QAT (Quantization-Aware Training)** — Training with fake quantization in the forward pass and a
straight-through estimator in the backward, so the model learns to tolerate its own quantization error.
MoMQGE's training mode. Contrast with PTQ.
→ [04 §7](04-mixed-precision-and-quantization.md#7-fake-quantization-and-the-straight-through-estimator)

**Quantization error** — The difference between a value and its quantize-then-dequantize
reconstruction. For a uniform quantizer with step `Delta`, the RMS error is `Delta / sqrt(12)`. At
MoMQGE's settings this is ~0.8% of weight std for INT8 per-channel and **~54%** for ternary abs-mean —
a 68× gap.
→ [04 §11](04-mixed-precision-and-quantization.md#11-quantization-error-analysis)

### R

**Residual stream** — The hidden-state vector carried through the network, with each sublayer adding its
output to it. In MoMQGE it is FP16. The mental model of a shared read/write bus.
→ [01 §2](01-architecture-overview.md#2-the-residual-stream-one-mental-model-for-the-whole-network)

**RMSNorm** — A normalization layer computing `y_i = gamma_i · x_i / sqrt(mean(x²) + eps)`, dropping
LayerNorm's mean-subtraction and bias. MoMQGE's normalization, applied before quantized projections to
stabilize the activation ranges that per-token INT8 scales depend on.
→ [01 §3.3](01-architecture-overview.md#33-rmsnorm)

**RoPE (Rotary Position Embedding)** — A positional encoding that rotates query and key vectors in 2D
subspaces by an angle proportional to absolute position, so their dot product depends only on relative
distance. Parameter-free and length-extrapolating. **Not specified by the manuscript** — an open
decision.
→ [01 §7.4–7.5](01-architecture-overview.md#74-rotary-position-embedding-rope)

**Router** — The small network producing expert-selection scores. MoMQGE's is a single FP16 linear
`d_model → 10`, 2,560 parameters per layer, never quantized.
→ [05 §3](05-mixture-of-experts.md#3-router-architectures)

**Router entropy** — `-Σ_e p_e log p_e` averaged over tokens. `log(10) = 2.303` indicates uniform
routing; 0 indicates a fully peaked distribution. Conditioned on token class, it is an independent
signal for H2.
→ [08 §5.4](08-evaluation.md#54-router-entropy-by-input-class)

**Router z-loss (v2)** — *PROPOSED.* `L_z = mean((logsumexp(z))^2)` over router logits, added in v2 to
prevent logit inflation. Three properties MUST be understood: (1) softmax is shift-invariant, so `L_z`
has **zero effect on the routing distribution** — it is a numerical stabilizer, not a balancing term,
and it cannot fix collapse; (2) it pins the logit gauge freedom that v1 identifies in
[05 §4.3](05-mixture-of-experts.md#43-renormalization-and-gradient-flow); (3) its scale at zero logits
is `ln(10)^2 ≈ 5.302`, roughly 5x a single layer's balanced `L_balance` floor of `1.0`, so `lambda_z`
MUST be set well below `lambda_balance = 0.01` or the router flattens to a constant. It matters more in
v2 than v1 because the MLP router has 39x the parameters.
→ [05 §13.6](05-mixture-of-experts.md#136-router-z-loss)

### S

**Scaling laws** — Empirical power-law relationships between loss and parameters, data, and compute.
For MoE, loss scales primarily with *active* parameters and data; total parameters beyond some multiple
of active give diminishing returns.
→ [07 §11](07-scaling-and-parallelism.md#11-scaling-laws-and-moe)

**SentencePiece** — A tokenizer library, not an algorithm. Treats input as a raw Unicode stream, encodes
spaces as a visible character (`▁`) for exact reversibility, and supports both BPE and unigram models.
→ [02 §5](02-tokenization-and-embeddings.md#5-sentencepiece-the-wrapper-not-the-algorithm)

**Sequence packing** — Concatenating tokenized documents into one stream with `<eos>` separators and
chunking into fixed-length windows. Zero waste, no padding mask. MoMQGE's recommended approach, with
exact-task examples kept **unpacked** to preserve provenance.
→ [03 §3](03-training-pipeline.md#3-from-text-to-token-sequences-packing-and-truncation)

**Soft-to-hard gap (v2)** — *PROPOSED.* The degradation in validation loss when the soft precision
mixture is replaced by a single hard selection per expert: `gap = L_val(hard) - L_val(soft)`, with
`recovery = L_val(hard) - L_val(hard + fine-tune)`. Named as risk 4 in the proposal, and the one most
likely to invalidate a positive result: a large `gap` with a small `recovery` means the soft phase was
measuring something the deployed model does not have. **Report the hard-selected evaluation, never the
soft one, as the model's quality.** A negative `gap` should be treated as suspicious and checked for a
bug in the mixture implementation.
→ [08 §16.8](08-evaluation.md#168-the-soft-to-hard-gap-protocol)

**Sparsity (activation)** — The property that only a fraction of parameters execute per token. MoE
provides activation sparsity but **not** memory sparsity — the whole expert pool must be resident.
MoMQGE attacks the memory side by making most experts cheap.
→ [05 §1.2](05-mixture-of-experts.md#12-the-two-savings-and-why-only-one-is-real-for-memory)

**STE (Straight-Through Estimator)** — Replacing a non-differentiable operation's gradient with the
identity. Implemented as `W + stop_gradient(Q(W) − W)`: correct forward value, unit gradient backward.
A biased estimator that permits training through quantizers.
→ [04 §7.3](04-mixed-precision-and-quantization.md#73-the-straight-through-estimator)

**SwiGLU** — A gated feed-forward: `W_down(SiLU(W_gate x) ⊗ (W_up x))`. Three projections, no bias in
MoMQGE. Identical topology for both expert groups — the requirement that makes precision the only
controlled difference.
→ [01 §8.2](01-architecture-overview.md#82-gated-linear-units-and-swiglu)

**Swamping** — The loss of a small optimizer update when added to a larger weight in a narrow format,
because the update is below the format's spacing at that magnitude. The reason FP32 master weights are
mandatory.
→ [04 §3.1](04-mixed-precision-and-quantization.md#31-the-canonical-recipe)

### T

**Tensor parallelism (TP)** — Splitting individual weight matrices across devices so one layer's
computation is distributed, combined by all-reduce. Attention shards by head; SwiGLU shards along
`d_ff`. Bounded by `n_heads = 4` and `d_ff = 512` for MoMQGE.
→ [07 §5](07-scaling-and-parallelism.md#5-tensor-parallelism)

**Ternary quantization** — Constraining weights to `{-1, 0, +1}` times a single per-tensor scale.
Information-theoretic cost `log2(3) ≈ 1.585` bits; physical INT2 cost 2 bits. RMS quantization error
~54% of weight std.
→ [04 §8.1](04-mixed-precision-and-quantization.md#81-ternary-weight-quantizer)

**Top-k selection** — Choosing the `k` highest-scoring experts per token. MoMQGE uses `k = 2`, global
over all 10. Non-differentiable, so gradient reaches the router only through the selected experts' gate
weights and the balance loss.
→ [05 §4](05-mixture-of-experts.md#4-top-k-selection-and-gate-renormalization)

**Top-p (nucleus) sampling** — Sampling from the smallest set of tokens whose cumulative probability
reaches `p`. Adapts to distribution shape, unlike fixed top-k.
→ [06 §6.5](06-inference-and-decoding.md#65-top-p-nucleus-sampling)

### U

**Up-cycling** — Converting a pretrained dense checkpoint into an MoE by replicating its FFN into
multiple experts and adding a router. Permitted by manuscript §7.3 but must be held fixed across
variants. Recommended for a later study, not the primary experiment.
→ [03 §10.2](03-training-pipeline.md#102-up-cycling-from-a-dense-checkpoint)

### Z

**ZeRO (Zero Redundancy Optimizer)** — Sharding model states across data-parallel devices to remove
replication. Stage 1 shards optimizer states, stage 2 adds gradients, stage 3 (FSDP) adds parameters.
→ [07 §4.2](07-scaling-and-parallelism.md#42-the-three-stages)

**Zero point** — The integer `z` in an affine quantizer that maps a non-zero real value to integer 0,
making the representation asymmetric. MoMQGE uses `z = 0` everywhere (symmetric).
→ [04 §6.2](04-mixed-precision-and-quantization.md#62-symmetric-vs-asymmetric)

---

## 2. Symbol table

### Dimensions and counts

| Symbol | Meaning | Starter value |
|---|---|---|
| `B` | Batch size in sequences | TBD (≥16 recommended) |
| `T` | Sequence length / context length | 256 |
| `N` | Flattened token count, `B × T` | — |
| `L` | Transformer layers | 4 |
| `d` | `d_model`, residual-stream width | 256 |
| `h` | Attention heads | 4 |
| `dh` | Head dimension, `d/h` | 64 |
| `df` | Expert SwiGLU hidden width | 512 |
| `E` | Experts per layer | 10 |
| `k` | Experts selected per token | 2 |
| `V` | Vocabulary size | 16000 (placeholder; 8000 recommended) |
| `P` | Precise-group size | 2 |
| `T_grp` | Ternary capacity-group size | 8 |

### Tensors

| Symbol | Shape | Meaning |
|---|---|---|
| `X` | `[B, T, d]` | Hidden states (residual stream) |
| `W_Q, W_K, W_V, W_O` | `[d, d]` | Attention projections, INT8 fake-quant |
| `W_gate, W_up` | `[d, df]` | SwiGLU projections per expert |
| `W_down` | `[df, d]` | SwiGLU down projection per expert |
| `W_r` | `[d, E]` | Router projection, FP16 |
| `W_head` | `[V, d]` | LM head, FP16, untied |
| `Emb` | `[V, d]` | Token embedding, INT8 fake-quant per row |
| `logits` | `[B, T, V]` | Output distribution pre-softmax |

### Quantization

| Symbol | Meaning |
|---|---|
| `W` | Latent FP32 master weight |
| `W_hat`, `Q(W)` | Dequantized (fake-quantized) weight used in the forward pass |
| `alpha` | Ternary abs-mean scale, `max(mean(\|W\|), eps)` |
| `s_j` | INT8 per-output-channel weight scale, `max(\|W_j\|)/127` |
| `s_x`, `s_n` | INT8 per-token activation scale, `max(\|x\|)/127` |
| `q` | Integer quantized value |
| `Delta` | Quantization step size, `2R/(L−1)` |
| `S` | Loss scale (distinct from `s`, the quantization scale) |

### Routing

| Symbol | Meaning |
|---|---|
| `p_t` | Router softmax probabilities for token `t`, shape `[E]` |
| `S_t` | Index set of the top-2 experts for token `t` |
| `g_{t,e}` | Renormalized gate weight for expert `e` on token `t` |
| `frac_e` | Fraction of assignments received by expert `e` |
| `prob_e` | Mean router probability for expert `e` across the batch |
| `F_e` | The function computed by expert `e` |

### Learnable precision (v2, proposed)

| Symbol | Meaning |
|---|---|
| `b` | A precision choice, one of `{ternary, int2, int4, int8}` |
| `alpha_e` | Learnable precision logits for expert `e`, shape `[4]`, FP32 |
| `tau` | Softmax temperature for `P(b\|e)`; `2.0` at construction, annealed in Stage 3 |
| `P(b\|e)` | `softmax(alpha_e / tau)` — the precision distribution for expert `e` |
| `b*(e)` | `argmax_b P(b\|e)` — the hard selection, Stage 4 only |
| `Q_b(W)` | Expert weights quantized at precision `b` |
| `W_eff,e` | Effective weight: `sum_b P(b\|e) Q_b(W_e)` (soft) or `Q_{b*(e)}(W_e)` (hard) |
| `c_b` | Cost of choice `b`: `[1.585, 2, 4, 8]` theoretical, `[2, 2, 4, 8]` physical |
| `B_e` | Expected precision cost, `sum_b P(b\|e) c_b` |
| `u_e` | Utilization weight in `L_budget` — **ambiguous**, see decision D5 |
| `B_target` | Target budget; units depend on the `u_e` reading |
| `H_e` | Precision entropy, `-sum_b P(b\|e) log P(b\|e)`, max `ln 4 = 1.386` |

### Losses

| Symbol | Meaning |
|---|---|
| `L_CE` | Cross-entropy language-modeling loss |
| `L_balance` | Load-balancing auxiliary loss, `E · Σ_e frac_e · prob_e` |
| `L_total` | `L_CE + lambda_balance · Σ_l L_balance^(l)` |
| `lambda_balance` | Auxiliary loss coefficient, 0.01 |

### Losses (v2 additions, proposed)

| Symbol | Meaning |
|---|---|
| `L_LM` | v2 name for `L_CE`; unchanged in form |
| `L_bal` | v2 name for `L_balance`; unchanged in form and coefficient |
| `L_z` | Router z-loss, `mean((logsumexp(z))^2)`; `≈ 5.302` at zero logits |
| `L_budget` | Precision budget loss, `(sum_e u_e B_e − B_target)^2` |
| `lambda_z` | z-loss coefficient — **not specified in the proposal**; MUST be `< lambda_balance` |
| `lambda_budget` | Budget-loss coefficient — **not specified in the proposal**; start small |
| `L_total` (v2) | `L_LM + lambda_bal L_bal + lambda_z L_z + lambda_budget L_budget` |

### Evaluation

| Symbol | Meaning |
|---|---|
| `S` (specialization index) | `share_precise(exact) − share_precise(prose)`. Context distinguishes it from the loss scale |
| `H` | Router entropy, `−Σ_e p_e log p_e` |
| `BPB` | Bits per byte |
| `PPL` | Perplexity, `exp(L_val)` |

---

## 3. Notation conventions

| Convention | Meaning |
|---|---|
| `[a, b, c]` | Tensor shape with the listed dimensions |
| `⊗` | Elementwise (Hadamard) product |
| `||x||` | Euclidean norm; `max\|x\|` is the max absolute value |
| `sum_e`, `mean_t` | Explicit summation/averaging index, written out rather than as subscript notation |
| `stop_gradient(·)` | A term contributing to the forward value but not to the backward gradient |
| `1[condition]` | Indicator: 1 if true, 0 otherwise |
| `≈` | Approximate equality, used for rounded comparison points |
| **MUST / MUST NOT** | A requirement of the reference design or evaluation protocol |
| **SHOULD** | Strongly recommended; deviations recorded in the run config |
| **MAY** | An ablation or implementation freedom |
| **HYPOTHESIS** | An unverified prediction; must be labelled as such in any report |

---

## 4. Precision quick-reference

The full map with rationale is in
[Document 04 §5.2](04-mixed-precision-and-quantization.md#52-momqges-explicit-precision-map). Summary:

| Component | Precision | Quantizer |
|---|---|---|
| Token embedding | INT8 | Per-row symmetric weight scale; quantized at lookup |
| Q, K, V, O weights | INT8 | Per-output-channel symmetric |
| Q, K, V, O input activations | INT8 | Per-token symmetric |
| Attention scores, softmax | FP16/FP32 | None |
| Router | FP16 | None |
| Gate renormalization | FP16 | None |
| Precise experts (×2) weights | INT8 | Per-output-channel symmetric |
| Capacity experts (×8) weights | Ternary | Per-tensor abs-mean |
| All expert input activations | INT8 | Per-token symmetric — **same quantizer for both groups** |
| SwiGLU nonlinearity | FP16 | None |
| Aggregation, residual stream | FP16 | None (FP32 accumulation as ablation only) |
| Final RMSNorm | FP32 reduction, FP16 out | None |
| LM head | FP16, untied | None |
| Logits | FP16 | None |
| Cross-entropy | FP32 accumulation | None |
| Master weights, Adam states | FP32 | None |

**Format reference:**

| Format | Bits | Exp | Mantissa | Max finite | Min normal |
|---|---|---|---|---|---|
| FP32 | 32 | 8 | 23 | 3.4e38 | 1.2e-38 |
| TF32 | 19* | 8 | 10 | 3.4e38 | 1.2e-38 |
| FP16 | 16 | 5 | 10 | **65504** | 6.1e-5 |
| BF16 | 16 | 8 | 7 | 3.4e38 | 1.2e-38 |
| FP8 E4M3 | 8 | 4 | 3 | 448 | 2^-6 |
| FP8 E5M2 | 8 | 5 | 2 | 57344 | 2^-14 |

\* Compute-only; never stored.

**v2 precision choices (proposed).** In MoMQGE-LP the expert-weight rows of the table above become a
*learned* outcome. The four available choices, with the conventions each MUST be reported under:

| Choice | Levels | Scale convention | Theoretical cost | Physical cost | Bytes per expert |
|---|---|---|---|---|---|
| `ternary` | `{-1, 0, +1}` (3) | abs-mean, per tensor | `log2(3) = 1.585` | 2 bits | `98,316` |
| `int2` | `{-2, -1, 0, +1}` (4) | abs-max-derived, per output channel | 2 | 2 bits | `103,424` |
| `int4` | `-8 … +7` (16) | abs-max-derived, per output channel | 4 | 4 bits | `201,728` |
| `int8` | `-127 … +127` (255) | abs-max-derived, per output channel | 8 | 8 bits | `398,336` |

Three points that MUST be stated wherever this table is used:

1. **`ternary` and `int2` are storage-identical in value bytes** (`98,304 B` each) and differ only in
   scale metadata (`12 B` vs `5,120 B`). A byte total cannot distinguish them; the allocation MUST be
   reported **by name**.
2. **The `int8` range MUST be `[-127, +127]` (255 levels), not `[-128, +127]` (256).** The generic
   formula `q_min = -2^(b-1)` would give the latter, which differs from v1's INT8 operator and would
   confound the Baseline-vs-E1 comparison.
3. **The 2-bit level set is asymmetric about zero.** A symmetric scale must therefore either waste the
   `-2` level or clip the positive tail; the convention MUST be chosen and recorded.

→ [04 §14.2–14.3](04-mixed-precision-and-quantization.md#142-symmetric-uniform-quantization-for-2--4--8-bit)

---

## 5. Formula reference

All formulas as specified in the manuscript, collected.

### Quantizers

```
TERNARY  (per tensor)
   alpha = max( mean(|W|), eps )
   Q_T(W) = alpha * clip( round(W / alpha), -1, +1 )          values in {-1, 0, +1} * alpha
   W_STE  = W + stop_gradient( Q_T(W) - W )

INT8 WEIGHTS  (per output channel j)
   s_j    = max( max_i |W[j,i]|, eps ) / 127
   Q_8(W_j) = s_j * clip( round(W_j / s_j), -127, +127 )

INT8 ACTIVATIONS  (per token n)
   s_n    = max( max_f |X[n,f]|, eps ) / 127
   Q_A(X_n) = s_n * clip( round(X_n / s_n), -128, +127 )
```

### Quantizers (v2, proposed)

```
UNIFORM 2 / 4 / 8-bit  (per output channel j)
   q_min = -2^(b-1)                    q_max = 2^(b-1) - 1
   s_j   = max( max_i |W[j,i]|, eps ) / q_max
   Q_b(W_j) = s_j * clip( round(W_j / s_j), q_min, q_max )

   b = 2:  q_min = -2, q_max = +1  ->  levels { -2, -1, 0, +1 }  (4 levels, ASYMMETRIC about zero)
   b = 4:  q_min = -8, q_max = +7  ->  16 levels
   b = 8:  MUST use [-127, +127] (255 levels) to match the v1 INT8 operator, NOT [-128, +127]

WARNING  the drafted formula q_max = 2^(b-1) - 1 alone gives q_max = 1 at b = 2,
         i.e. levels { -1, 0, +1 } -- THREE levels, not four. That silently turns
         int2 into ternary with a different scale. Invariant B3 tests for this.

TERNARY  (v2)  unchanged from v1: abs-mean, per tensor, symbols in {-1, 0, +1}
```

### Architecture

```
RMSNORM
   y_i = gamma_i * x_i / sqrt( mean(x^2) + eps )

ATTENTION SUB_LAYER
   h1 = h + Attention( RMSNorm(h) )

ATTENTION
   S = Q K^T / sqrt(dh)          A = softmax(S + causal_mask)          O = A V

SWIGLU EXPERT
   F_e(x) = W_down ( SiLU(W_gate x)  ⊗  (W_up x) )          SiLU(z) = z * sigmoid(z)

MOE SUB_LAYER
   h2 = h1 + MoE( RMSNorm(h1) )
```

### Routing

```
p_t    = softmax( W_r · RMSNorm(h1)_t )                       over all E = 10
S_t    = indices of the 2 largest entries of p_t
g_t,e  = p_t,e / sum_{j in S_t} p_t,j                         for e in S_t
y_t    = sum_{e in S_t} g_t,e · F_e( RMSNorm(h1)_t )          in FP16
```

### Routing (v2, proposed)

```
MLP ROUTER  (FP16, never quantized)
   z1     = GELU( h W1 + b1 )        W1 [d, 256]    b1 [256]
   z2     = GELU( z1 W2 + b2 )       W2 [256, 128]  b2 [128]
   logits = z2 W3 + b3               W3 [128, E]    b3 [E]

   params per layer = 65,536 + 32,768 + 1,280 + 394 = 99,978
   x 4 layers       = 399,912        (v1 router: 10,240 -> ratio 39.05)
   serialized FP16  = 799,824 B = 0.800 MB   (v1: 20,480 B = 0.020 MB)

TOP-K  (unchanged from v1; global over all E, never per-group)
   p_t    = softmax(logits_t)
   S_t    = indices of the k largest entries of p_t
   g_t,e  = p_t,e / clamp( sum_{j in S_t} p_t,j, min=1e-8 )
```

### Losses

```
CROSS-ENTROPY
   CE(z, y) = logsumexp(z) - z_y
   logsumexp(z) = max(z) + log( sum_i exp(z_i - max(z)) )

LOAD BALANCE  (per layer)
   frac_e = assignments_to_e / total_assignments
   prob_e = mean over tokens of p[token, e]
   L_balance = E * sum_{e=1..E} frac_e * prob_e                E = 10

TOTAL
   L = L_CE + lambda_balance * sum_{l=1..L} L_balance^(l)      lambda_balance = 0.01
```

### Losses (v2, proposed)

```
L_total = L_LM + lambda_bal * L_bal + lambda_z * L_z + lambda_budget * L_budget

L_LM    = CE(logits, targets)                          (unchanged from v1)
L_bal   = E * sum_e frac_e * prob_e                    (unchanged; lambda_balance = 0.01)

L_z     = mean( ( logsumexp(z) )^2 )                   z = router logits [N, E]
          at zero logits: ln(10)^2 = 5.302             -> lambda_z MUST be << lambda_balance
          softmax is shift-invariant, so L_z has ZERO effect on the routing distribution

L_budget = ( sum_e u_e * B_e  -  B_target )^2
   B_e   = sum_b P(b|e) * c_b
   c     = [1.585, 2, 4, 8]  theoretical   |   [2, 2, 4, 8]  physical
   u_e   = AMBIGUOUS:  frac_e (per-slot)  or  1 (pool inventory)      <- decision D5

   at uniform init (alpha_e = 0, P(b|e) = 1/4):   B_e = 15.585 / 4 = 3.896 bits
      per-slot reading (u_e = 0.1, B_target = 3):   L_budget = (3.896 - 3)^2  =  0.803
      pool reading     (u_e = 1,   B_target = 32):  L_budget = (38.96 - 32)^2 = 48.48
      ratio = 60.4x          gradient flows ONLY through P(b|e), never through u_e
```

### AdamW

```
m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
m_hat = m_t / (1 - beta1^t)          v_hat = v_t / (1 - beta2^t)
theta_t = theta_{t-1} - lr * ( m_hat / (sqrt(v_hat) + eps)  +  lambda * theta_{t-1} )
```

### Learning-rate schedule

```
warmup  (t <= W):    lr(t) = max_lr * t / W
cosine  (W < t <= T_total):
   progress = (t - W) / (T_total - W)
   lr(t) = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))
```

### Gradient clipping

```
g_norm = sqrt( sum_p ||g_p||^2 )
if g_norm > max_norm:   g_p <- g_p * (max_norm / g_norm)   for all p
```

### Bit budgets

```
THEORETICAL   (ternary = log2(3) = 1.585 bits)
   MoMQGE      : 2*8 + 8*1.585 = 28.68 units
   all-ternary : 28.68 / 1.585 ≈ 18 experts
   all-4-bit   : 28.68 / 4     ≈  7 experts

PHYSICAL      (ternary packed as INT2 = 2 bits)
   MoMQGE      : 2*8 + 8*2 = 32 units
   all-ternary : 32 / 2 = 16 experts
   all-4-bit   : 32 / 4 =  8 experts
```

### Bit budgets (v2, proposed)

```
COST VECTORS  (order: ternary, int2, int4, int8)
   theoretical : [ 1.585, 2, 4, 8 ]
   physical    : [ 2,     2, 4, 8 ]      <- ternary and int2 are STORAGE-IDENTICAL

POOL BUDGETS at E = 10  (bit-units per weight element position)
                        theoretical    physical
   all ternary           :   15.85          20
   all int2              :   20.00          20
   all int4              :   40.00          40
   all int8              :   80.00          80
   8 ternary + 2 int8    :   28.68          32      <- exactly the v1 Baseline
   8 int2    + 2 int8    :   32.00          32      <- +11.6% theoretical vs v1

BOTH conventions MUST be reported for every v2 memory number.
A byte total alone cannot distinguish an all-ternary pool from an all-int2 pool.

PER-EXPERT BYTES  (393,216 weights)
   ternary : 98,304 values +     12 scales =  98,316 B    scale overhead 0.012%
   int2    : 98,304 values +  5,120 scales = 103,424 B    scale overhead 5.21%
   int4    :196,608 values +  5,120 scales = 201,728 B    scale overhead 2.60%
   int8    :393,216 values +  5,120 scales = 398,336 B    scale overhead 1.30%

PER DECODE STEP  (8 slots = k=2 experts x 4 layers)
   all ternary : 786,528 B = 0.787 MB     all int4 : 1,613,824 B = 1.614 MB
   all int2    : 827,392 B = 0.827 MB     all int8 : 3,186,688 B = 3.187 MB
   expert spread = 2,400,160 B = 2.400 MB
```

### Quantization error

```
uniform quantizer, step Delta:   RMS error = Delta / sqrt(12)

INT8 per-channel  (L = 255, R = max|W_j|):
   Delta = R / 127;   RMS = R / 439.9;   ≈ 0.8% of weight std

ternary abs-mean  (alpha = 0.798 sigma, threshold = 0.399 sigma):
   RMS ≈ 0.542 sigma;   ≈ 54% of weight std
   ratio to INT8: ≈ 68x
```

### Evaluation

```
PERPLEXITY         PPL = exp(L_val)
BITS PER BYTE      BPB = (L_val * n_tokens) / (n_bytes * ln 2)
SPECIALIZATION     S = share_precise(exact tokens) - share_precise(prose tokens)
ROUTER ENTROPY     H = -sum_e p_e log p_e           (log 10 = 2.303 at uniform)
McNEMAR            chi2 = (|n_10 - n_01| - 1)^2 / (n_10 + n_01)
BINOMIAL SE        SE = sqrt( p(1-p) / n )
```

### Evaluation (v2, proposed)

```
PRECISION ENTROPY  H_e = -sum_b P(b|e) log P(b|e)        max ln 4 = 1.386
                   NOT router entropy (max ln 10 = 2.303); never share an axis

TRAFFIC-WEIGHTED MEAN PRECISION   = sum_e frac_e * c(b*(e))
UNWEIGHTED POOL MEAN              = sum_e c(b*(e)) / E
   these differ whenever traffic is not uniform across precisions;
   reporting only the unweighted mean can understate cost substantially

SOFT-TO-HARD
   A = soft-phase      B = hard-selected      C = hard + fine-tune
   gap      = L_val(B) - L_val(A)
   recovery = L_val(B) - L_val(C)
   report B or C as the model's quality, NEVER A

V2 CRITERIA
   V1  |L_val(v2 hard) - L_val(Baseline)| <= Baseline seed spread
   V2  traffic-weighted mean physical bits  <  Baseline 32/10 = 3.200
   V3  gap <= Baseline seed spread
   V2 SUPPORTED  <=>  V1 AND V2 AND V3
```

### Memory

```
KV CACHE           per token per layer = 2 * n_heads * head_dim * bytes = 2 * d * bytes
                   MoMQGE: 2 * 256 * 2 = 1,024 bytes/token/layer
                   full context T=256, L=4: 1 MB per sequence

QAT MODEL STATES   14 bytes per parameter (4 master + 2 grad + 4 m + 4 v)
                   starter: 25.0M * 14 = 350 MB
```

---

## 6. Acronyms

| Acronym | Expansion |
|---|---|
| BPB | Bits per byte |
| BPE | Byte-Pair Encoding |
| CE | Cross-entropy |
| CP | Context parallelism |
| DP | Data parallelism |
| EP | Expert parallelism |
| FFN | Feed-forward network |
| FP16 / BF16 / FP8 | Half / bfloat16 / 8-bit floating point |
| FSDP | Fully Sharded Data Parallel |
| GEMM | General matrix multiply |
| GQA | Grouped-Query Attention |
| INT8 / INT4 / INT2 | 8-, 4-, 2-bit signed integer |
| ITL | Inter-token latency |
| KV | Key-value (cache) |
| LM | Language model |
| LP | Learnable Precision (the "LP" in MoMQGE-LP) |
| MoE | Mixture-of-Experts |
| MoMQGE | Mixture of Mixed-Quantized Gated Experts — this project's mixed-precision MoE architecture (v1) |
| MoMQGE-LP | MoMQGE with Learnable Precision — the **proposed** v2 architecture |
| MQA | Multi-Query Attention |
| NFKC | Unicode Normalization Form Compatibility Composition |
| OOV | Out-of-vocabulary |
| PP | Pipeline parallelism |
| PPL | Perplexity |
| PTQ | Post-training quantization |
| QAT | Quantization-aware training |
| RMS | Root mean square |
| RoPE | Rotary Position Embedding |
| RQ | Research question |
| SE | Standard error |
| STE | Straight-through estimator |
| TP | Tensor parallelism |
| TTFT | Time to first token |
| ZeRO | Zero Redundancy Optimizer |

---

## 7. References cited in the manuscript

Reproduced from the manuscript's reference list, with the relevance to MoMQGE noted. These works were
cited by the design document; they have not been independently verified for this documentation set.

**[1] MoTE — Mixture of Ternary Experts for Memory-efficient Large Multimodal Models.**
H. Wang, J. Xu, R. Wang, Y. Feng, Y. Zhai, P. Pei, X. Cai, and X. Chen. arXiv:2506.14435, 2025.
https://arxiv.org/abs/2506.14435
*The closest ternary-expert precedent. Up-cycles a dense checkpoint and retains the pretrained FFN as a
shared expert. MoMQGE differs by placing INT8 experts inside the routed inventory and using no separate
full-precision shared FFN.* → [05 §10.2](05-mixture-of-experts.md#102-the-most-important-contrast-motes-shared-expert)

**[2] MxMoE — Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design.**
H. Duanmu, X. Li, Z. Yuan, S. Zheng, J. Duan, X. Zhang, and D. Lin. arXiv:2505.05799, 2025.
https://arxiv.org/abs/2505.05799
*Mixed-precision MoE from algorithmic and systems angles; develops mixed-precision GroupGEMM. Shares the
premise that precision should not be uniform, but derives the assignment rather than fixing it. Directly
relevant to the dispatch problem MoMQGE would face in production.*
→ [05 §8.4](05-mixture-of-experts.md#84-strategy-3-grouped--batched-gemm),
[07 §7.5](07-scaling-and-parallelism.md#75-momqges-heterogeneous-experts-under-ep--the-sharp-problem)

**[3] Dynamic Expert Quantization for Scalable Mixture-of-Experts Inference (DynaExq).**
K. Chu, D. Xiang, Z. Shen, Y. Yang, Z. Liu, and W. Zhang. arXiv:2511.15015, 2025; revised September
2026. https://arxiv.org/abs/2511.15015
*Treats expert precision as a runtime resource, promoting or demoting by hotness under a memory budget.
MoMQGE assigns precision statically at construction.* → [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**[4] DPA-MoE — A Runtime Precision Control Framework for MoE Inference.**
J. Kim, H. Lee, S. Shin, H. Kim, D. Lee, and S. Kim. Findings of the Association for Computational
Linguistics: EMNLP 2026, pp. 22761–22778, 2026.
https://aclanthology.org/2026.findings-emnlp.1076/
*Allocates variable-precision chunks to already-routed experts from live routing signals. Same
dynamic-versus-static contrast as [3].* → [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**[5] ButterflyMoE — Sub-Linear Ternary Experts via Structured Butterfly Orbits.**
A. Karmore. arXiv:2601.13563, 2026. https://arxiv.org/abs/2601.13563
*Attacks the linear memory growth of independent experts by deriving expert transformations from a
shared ternary substrate. A possible future direction; the MoMQGE prototype uses independently
parameterized experts to isolate the precision effect.* → [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents)

**[6] BitNet b1.58 2B4T Technical Report.**
S. Ma, H. Wang, S. Huang, X. Zhang, Y. Hu, T. Song, Y. Xia, and F. Wei. arXiv:2504.12285, 2025.
https://arxiv.org/abs/2504.12285
*Demonstrates native ternary language modeling at billion-parameter scale. Motivates the ternary expert
representation; does not by itself establish the quality of a model that mixes routed INT8 with routed
ternary experts.* → [04 §11.3](04-mixed-precision-and-quantization.md#113-ternary-abs-mean)

**[7] BitNet Distillation.**
X. Wu, S. Huang, W. Wang, T. Song, L. Dong, Y. Xia, and F. Wei. arXiv:2510.13998, 2025.
https://arxiv.org/abs/2510.13998
*A staged fine-tuning pipeline converting full-precision models to ternary. Relevant to MoMQGE's
deferred up-cycling study.* → [03 §10.2](03-training-pipeline.md#102-up-cycling-from-a-dense-checkpoint)

---

## 8. Further reading by topic

Foundational works referenced implicitly throughout this documentation set. Listed by topic for
orientation; not part of the manuscript's citation list.

### Attention and Transformer architecture

- Vaswani et al., *Attention Is All You Need* (2017) — the original Transformer, sinusoidal positions,
  post-norm.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021) — RoPE.
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019) — RMSNorm.
- Dao et al., *FlashAttention* (2022) and *FlashAttention-2* (2023) — IO-aware exact attention.
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* (2023) — grouped-query
  attention.
- Shazeer, *GLU Variants Improve Transformer* (2020) — SwiGLU and the gated-FFN family.

### Mixture of Experts

- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*
  (2017) — the origin of the noisy top-k router, capacity factors, and the load-balancing auxiliary
  loss.
- Fedus et al., *Switch Transformers* (2022) — top-1 routing and the `E · Σ frac_e · prob_e` balance
  loss that MoMQGE adopts.
- Lepikhin et al., *GShard* (2021) — expert parallelism and the all-to-all dispatch pattern.
- Riquelme et al., *V-MoE* (2021) — expert-choice routing and heterogeneous expert sizing.
- Rajbhandari et al., *DeepSpeed-MoE* (2022) — inference-time expert parallelism and pruning.

### Quantization

- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
  Inference* (2018) — the symmetric/asymmetric, per-channel/per-tensor framework.
- Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference: A whitepaper*
  (2018) — the standard survey of granularity and error analysis.
- Hubara et al., *Quantization-Aware Training* (2017) — QAT and the straight-through estimator.
- Dettmers et al., *LLM.int8()* (2022) — outlier-channel behaviour in LLM activations.
- Xiao et al., *SmoothQuant* (2023) — migrating quantization difficulty from activations to weights.
- Frantar et al., *GPTQ* (2023) — post-training quantization to 4 bits and below.
- Ma et al., *The Era of 1-bit LLMs* (2024) — the BitNet position paper on ternary language models.

### Mixed-precision training

- Micikevicius et al., *Mixed Precision Training* (2018) — FP32 master weights, dynamic loss scaling,
  autocast.
- NVIDIA, *Training with Mixed Precision* documentation — the operational reference for autocast
  op categories.

### Scaling and parallelism

- Kaplan et al., *Scaling Laws for Neural Language Models* (2020).
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022) — Chinchilla.
- Rajbhandari et al., *ZeRO* (2020) — sharded data parallelism.
- Zhao et al., *PyTorch FSDP* (2023) — the FSDP implementation and its trade-offs.
- Shoeybi et al., *Megatron-LM* (2020) — tensor parallelism for Transformers.
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*
  (2021) — 3D parallelism composition and the 1F1B schedule.
- Clark et al., *Unified Scaling Laws for Routed Language Models* (2022) — MoE scaling behaviour.

### Tokenization

- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (2016) — BPE for NLP.
- Kudo & Richardson, *SentencePiece* (2018).
- Kudo, *Subword Regularization* (2018) — unigram LM tokenizers and stochastic encoding.
- Wu et al., *Google's Neural Machine Translation System* (2016) — WordPiece.

### Decoding and inference

- Holtzman et al., *The Curious Case of Neural Text Degeneration* (2020) — top-p / nucleus sampling.
- Fan et al., *Hierarchical Neural Story Generation* (2018) — top-k sampling.
- Vijayakumar et al., *Diverse Beam Search* (2018).
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023).
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023)
  — vLLM and paged KV caches.
- Pope et al., *Efficiently Scaling Transformer Inference* (2022) — prefill/decode cost analysis.

### Evaluation

- Radford et al., *Language Models are Unsupervised Multitask Learners* (2019) — zero-shot evaluation
  methodology and its limits.
- Hendrycks et al., *Measuring Massive Multitask Language Understanding* (2021) — MMLU.
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021) — GSM8K.
- Chen et al., *Evaluating Large Language Models Trained on Code* (2021) — HumanEval and pass@k.
- Miller, *Adding Error Bars to Evals* (2024) — statistical practice for LLM evaluation, including
  paired instance-level tests.
- Carlini et al., *Quantifying Memorization Across Neural Language Models* (2022) — canary-string
  methodology.

---

## 9. Document cross-reference index

Where each major topic is covered.

| Topic | Primary | Also |
|---|---|---|
| Transformer block structure | [01 §9](01-architecture-overview.md#9-the-complete-momqge-block) | — |
| Multi-head attention | [01 §5](01-architecture-overview.md#5-multi-head-attention) | [07 §5.2](07-scaling-and-parallelism.md#52-attention-shard-by-head) |
| Causal masking | [01 §6](01-architecture-overview.md#6-causal-masking) | [06 §3.3](06-inference-and-decoding.md#33-the-decode-step-attention-computation) |
| Positional encoding | [01 §7](01-architecture-overview.md#7-positional-encoding) | [06 §5.3](06-inference-and-decoding.md#53-position-tracking) |
| RMSNorm | [01 §3.3](01-architecture-overview.md#33-rmsnorm) | [04 §5.2](04-mixed-precision-and-quantization.md#52-momqges-explicit-precision-map) |
| SwiGLU | [01 §8.2](01-architecture-overview.md#82-gated-linear-units-and-swiglu) | [07 §5.4](07-scaling-and-parallelism.md#54-swiglu-under-tensor-parallelism) |
| Parameter counting | [01 §10](01-architecture-overview.md#10-parameter-counting-for-the-starter-configuration) | [04 §9.4](04-mixed-precision-and-quantization.md#94-what-else-occupies-bytes) |
| BPE / SentencePiece | [02 §3–5](02-tokenization-and-embeddings.md#3-byte-pair-encoding-bpe) | — |
| Number tokenization | [02 §6.1](02-tokenization-and-embeddings.md#61-number-tokenization--the-arithmetic-killer) | [08 §14.1](08-evaluation.md#141-the-two-threats-that-most-endanger-the-experiment) |
| Vocabulary sizing | [02 §7](02-tokenization-and-embeddings.md#7-vocabulary-sizing-the-arithmetic) | [06 §4.5](06-inference-and-decoding.md#45-active-weight-reads-per-decode-step) |
| Embedding quantization | [02 §9](02-tokenization-and-embeddings.md#9-int8-embedding-quantization-in-momqge) | [04 §8](04-mixed-precision-and-quantization.md#8-the-momqge-quantizers) |
| Weight tying | [02 §10](02-tokenization-and-embeddings.md#10-the-output-head-and-weight-tying) | [01 §9.1](01-architecture-overview.md#91-why-the-lm-head-is-untied) |
| Data preparation | [03 §2](03-training-pipeline.md#2-corpus-selection-and-preparation) | — |
| Sequence packing | [03 §3](03-training-pipeline.md#3-from-text-to-token-sequences-packing-and-truncation) | [05 §9.2](05-mixture-of-experts.md#92-group-statistics--the-h2-signals) |
| Cross-entropy | [03 §5.2](03-training-pipeline.md#52-cross-entropy) | [01 §11.2](01-architecture-overview.md#112-cross-entropy) |
| AdamW | [03 §6](03-training-pipeline.md#6-optimization-adamw) | [04 §3.1](04-mixed-precision-and-quantization.md#31-the-canonical-recipe) |
| LR schedule | [03 §7](03-training-pipeline.md#7-learning-rate-scheduling-warmup-and-cosine-decay) | — |
| QAT loop | [03 §9](03-training-pipeline.md#9-the-quantization-aware-training-loop) | [04 §7](04-mixed-precision-and-quantization.md#7-fake-quantization-and-the-straight-through-estimator) |
| FP16/BF16/FP8 formats | [04 §2](04-mixed-precision-and-quantization.md#2-floating-point-formats) | [09 §4](#4-precision-quick-reference) |
| Loss scaling | [04 §4](04-mixed-precision-and-quantization.md#4-loss-scaling) | — |
| Quantization fundamentals | [04 §6](04-mixed-precision-and-quantization.md#6-quantization-fundamentals) | — |
| STE | [04 §7.3](04-mixed-precision-and-quantization.md#73-the-straight-through-estimator) | [03 §9.3](03-training-pipeline.md#93-verifying-the-ste) |
| Ternary quantizer | [04 §8.1](04-mixed-precision-and-quantization.md#81-ternary-weight-quantizer) | [04 §11.3](04-mixed-precision-and-quantization.md#113-ternary-abs-mean) |
| INT8 quantizers | [04 §8.2–8.3](04-mixed-precision-and-quantization.md#82-int8-weight-quantizer) | — |
| Bit accounting | [04 §9](04-mixed-precision-and-quantization.md#9-bit-accounting-the-discipline) | [08 §7](08-evaluation.md#7-memory-accounting-protocol) |
| Precision rationale | [04 §10](04-mixed-precision-and-quantization.md#10-precision-allocation-rationale) | [01 §4.4](01-architecture-overview.md#44-momqges-attention-precision-contract) |
| Deployment gap | [04 §12](04-mixed-precision-and-quantization.md#12-from-fake-quantization-to-real-deployment) | [06 §12](06-inference-and-decoding.md#12-what-fake-quantization-means-for-inference-measurements) |
| MoE anatomy | [05 §2](05-mixture-of-experts.md#2-anatomy-of-an-moe-layer) | [01 §9](01-architecture-overview.md#9-the-complete-momqge-block) |
| Router design | [05 §3](05-mixture-of-experts.md#3-router-architectures) | — |
| Top-k and gates | [05 §4](05-mixture-of-experts.md#4-top-k-selection-and-gate-renormalization) | — |
| Capacity factors | [05 §5](05-mixture-of-experts.md#5-expert-capacity-and-token-dropping) | — |
| Load balancing | [05 §6](05-mixture-of-experts.md#6-load-balancing-the-auxiliary-loss) | [03 §5.4](03-training-pipeline.md#54-the-total-momqge-objective) |
| Precise-group starvation | [05 §7](05-mixture-of-experts.md#7-precise-group-starvation-the-momqge-specific-risk) | [08 §5.6](08-evaluation.md#56-training-dynamics) |
| Dispatch strategies | [05 §8](05-mixture-of-experts.md#8-dispatch-from-routing-decisions-to-expert-execution) | [06 §9](06-inference-and-decoding.md#9-moe-specific-inference-behaviour) |
| Routing telemetry | [05 §9](05-mixture-of-experts.md#9-routing-telemetry) | [08 §5](08-evaluation.md#5-routing-evaluation--testing-h2) |
| Related work positioning | [05 §10](05-mixture-of-experts.md#10-momqge-against-its-precedents) | [09 §7](#7-references-cited-in-the-manuscript) |
| Prefill / decode | [06 §2](06-inference-and-decoding.md#2-prefill-and-decode-the-two-phases) | — |
| KV cache | [06 §3–4](06-inference-and-decoding.md#3-the-kv-cache) | — |
| Sampling strategies | [06 §6](06-inference-and-decoding.md#6-decoding-strategies) | — |
| Stopping and scoring | [06 §8](06-inference-and-decoding.md#8-stopping-criteria) | [08 §3.5](08-evaluation.md#35-exact-match-scoring-implementation) |
| Serving | [06 §10](06-inference-and-decoding.md#10-batched-serving) | — |
| Memory model of training | [07 §2](07-scaling-and-parallelism.md#2-the-memory-model-of-training) | [04 §3.2](04-mixed-precision-and-quantization.md#32-memory-accounting-for-mixed-precision-training) |
| ZeRO / FSDP | [07 §4](07-scaling-and-parallelism.md#4-zero-and-fsdp-sharded-data-parallelism) | — |
| Tensor parallelism | [07 §5](07-scaling-and-parallelism.md#5-tensor-parallelism) | — |
| Pipeline parallelism | [07 §6](07-scaling-and-parallelism.md#6-pipeline-parallelism) | — |
| Expert parallelism | [07 §7](07-scaling-and-parallelism.md#7-expert-parallelism--the-moe-axis) | [05 §8.5](05-mixture-of-experts.md#85-strategy-4-all-to-all-for-expert-parallelism) |
| Scaling laws | [07 §11](07-scaling-and-parallelism.md#11-scaling-laws-and-moe) | — |
| Scale-up path | [07 §13](07-scaling-and-parallelism.md#13-the-momqge-scale-up-path) | — |
| Perplexity / BPB | [08 §2](08-evaluation.md#2-general-language-quality-loss-and-perplexity) | — |
| Exact-task evaluation | [08 §3](08-evaluation.md#3-exact-arithmetic-evaluation) | [02 §6](02-tokenization-and-embeddings.md#6-tokenizer-properties-that-matter-for-momqge) |
| Code evaluation | [08 §4](08-evaluation.md#4-code-evaluation) | — |
| H2 measurement | [08 §5](08-evaluation.md#5-routing-evaluation--testing-h2) | [05 §7](05-mixture-of-experts.md#7-precise-group-starvation-the-momqge-specific-risk) |
| Statistical protocol | [08 §6](08-evaluation.md#6-statistical-protocol-seeds-variability-and-significance) | — |
| Memory reporting | [08 §7](08-evaluation.md#7-memory-accounting-protocol) | [04 §9.4](04-mixed-precision-and-quantization.md#94-what-else-occupies-bytes) |
| Latency protocol | [08 §8](08-evaluation.md#8-latency-and-throughput-protocol) | [06 §12](06-inference-and-decoding.md#12-what-fake-quantization-means-for-inference-measurements) |
| Success criterion | [08 §9](08-evaluation.md#9-the-pre-registered-success-criterion) | — |
| Ablations | [08 §10](08-evaluation.md#10-ablation-evaluation) | [05 §12](05-mixture-of-experts.md#12-ablations-and-what-each-would-show) |
| Threats to validity | [08 §14](08-evaluation.md#14-threats-to-validity) | every document's failure-mode section |

### v2 (MoMQGE-LP) topics

All **proposed**, not implemented. Each document's v2 section sits immediately before its checklist, so
existing section numbers and anchors are unchanged.

| Topic | Primary | Also |
|---|---|---|
| v2 architecture overview | [01 §13](01-architecture-overview.md#13-v2-momqge-lp-learnable-precision-heterogeneous-moe-proposed) | — |
| Two independent decisions | [01 §13.2](01-architecture-overview.md#132-two-independent-decisions) | [05 §13.5](05-mixture-of-experts.md#135-decoupling-three-rules) |
| Revised block-flow diagram | [01 §13.3](01-architecture-overview.md#133-revised-block-flow-diagram) | — |
| Parameter-count deltas | [01 §13.4](01-architecture-overview.md#134-parameter-count-deltas-derivable) | [05 §13.7](05-mixture-of-experts.md#137-memory-and-traffic-consequences) |
| Gradient starvation (v2) | [01 §13.5](01-architecture-overview.md#135-gradient-starvation-analysis) | — |
| Open decisions D1–D8 | [01 §13.6](01-architecture-overview.md#136-open-decisions-that-must-be-resolved-before-implementation) | [03 §14.5](03-training-pipeline.md#145-the-precision-budget-loss-and-the-u_e-ambiguity) |
| Unified quantization engine | [04 §14](04-mixed-precision-and-quantization.md#14-v2-the-unified-quantization-engine-proposed) | — |
| Symmetric uniform 2/4/8-bit | [04 §14.2](04-mixed-precision-and-quantization.md#142-symmetric-uniform-quantization-for-2--4--8-bit) | [09 §4](#4-precision-quick-reference) |
| The 2-bit correction | [04 §14.3](04-mixed-precision-and-quantization.md#143-the-2-bit-correction) | [09 §5](#5-formula-reference) |
| LearnablePrecision soft mixture | [04 §14.5](04-mixed-precision-and-quantization.md#145-learnableprecision-the-soft-mixture) | — |
| Hard precision selection | [04 §14.6](04-mixed-precision-and-quantization.md#146-hard-precision-selection-stage-4) | [06 §14.1](06-inference-and-decoding.md#141-only-a-hardened-checkpoint-has-an-inference-story) |
| v2 bit accounting | [04 §14.7](04-mixed-precision-and-quantization.md#147-bit-accounting-for-four-precision-choices) | [08 §16.7](08-evaluation.md#167-the-precision-budget-constraint) |
| Per-expert scale overhead | [04 §14.8](04-mixed-precision-and-quantization.md#148-per-expert-scale-overhead) | — |
| Invariants B1–B7 | [04 §14.9](04-mixed-precision-and-quantization.md#149-new-invariants-to-assert-v2) | — |
| Accumulation range per width | [04 §14.10](04-mixed-precision-and-quantization.md#1410-accumulation-range-for-the-new-widths) | [06 §14.5](06-inference-and-decoding.md#145-kernels-and-accumulation-per-width) |
| MLP router | [05 §13.1](05-mixture-of-experts.md#131-the-mlp-router) | [09 §1](#1-glossary) |
| Why logits, not probabilities | [05 §13.2](05-mixture-of-experts.md#132-why-the-router-returns-logits-not-probabilities) | — |
| Top-K logic (v2) | [05 §13.3](05-mixture-of-experts.md#133-top-k-routing-logic) | — |
| Precision granularity per expert | [05 §13.4](05-mixture-of-experts.md#134-precision-granularity-is-per-expert-not-per-token) | — |
| Decoupling rules | [05 §13.5](05-mixture-of-experts.md#135-decoupling-three-rules) | — |
| Router z-loss | [05 §13.6](05-mixture-of-experts.md#136-router-z-loss) | [03 §14.4](03-training-pipeline.md#144-the-composite-objective) |
| Four-precision dispatch | [05 §13.8](05-mixture-of-experts.md#138-dispatch-across-four-precisions) | [06 §14.5](06-inference-and-decoding.md#145-kernels-and-accumulation-per-width) |
| Four-stage schedule | [03 §14](03-training-pipeline.md#14-v2-four-stage-training-schedule-proposed) | — |
| Stage rules and decisions D7/D8 | [03 §14.2](03-training-pipeline.md#142-stage-rules-and-what-each-stage-must-not-do) | — |
| Token-budget mismatch (8.2%) | [03 §14.3](03-training-pipeline.md#143-the-token-budget-problem) | [08 §16.10](08-evaluation.md#1610-new-threats-to-validity) |
| Composite loss | [03 §14.4](03-training-pipeline.md#144-the-composite-objective) | [09 §5](#5-formula-reference) |
| Precision budget loss, `u_e` ambiguity | [03 §14.5](03-training-pipeline.md#145-the-precision-budget-loss-and-the-u_e-ambiguity) | [08 §16.7](08-evaluation.md#167-the-precision-budget-constraint) |
| Optimizer parameter groups | [03 §14.6](03-training-pipeline.md#146-optimizer-parameter-groups) | — |
| Temperature schedule | [03 §14.7](03-training-pipeline.md#147-temperature-schedule) | — |
| Run matrix Baseline / E1–E4 | [03 §14.8](03-training-pipeline.md#148-the-run-matrix) | [08 §16.9](08-evaluation.md#169-the-pre-registered-v2-criteria) |
| v2 checkpoint contents | [03 §14.9](03-training-pipeline.md#149-checkpoint-contents-v2-additions) | — |
| v2 evaluation dashboard | [08 §16.1](08-evaluation.md#161-the-v2-dashboard) | — |
| Precision distribution | [08 §16.2](08-evaluation.md#162-precision-distribution) | [04 §14.7](04-mixed-precision-and-quantization.md#147-bit-accounting-for-four-precision-choices) |
| Precision entropy | [08 §16.3](08-evaluation.md#163-precision-entropy) | [05 §13.9](05-mixture-of-experts.md#139-telemetry-additions) |
| Utilization × precision joint table | [08 §16.5](08-evaluation.md#165-expert-utilization-jointly-with-precision) | — |
| Extended memory accounting | [08 §16.6](08-evaluation.md#166-extended-memory-accounting) | [06 §14.3](06-inference-and-decoding.md#143-per-step-weight-reads) |
| Soft-to-hard gap protocol | [08 §16.8](08-evaluation.md#168-the-soft-to-hard-gap-protocol) | [04 §14.6](04-mixed-precision-and-quantization.md#146-hard-precision-selection-stage-4) |
| Pre-registered v2 criteria V1–V3 | [08 §16.9](08-evaluation.md#169-the-pre-registered-v2-criteria) | — |
| v2 threats to validity | [08 §16.10](08-evaluation.md#1610-new-threats-to-validity) | — |
| Inference after hardening | [06 §14](06-inference-and-decoding.md#14-v2-inference-after-hardening-proposed) | — |
| Per-step weight reads (v2) | [06 §14.3](06-inference-and-decoding.md#143-per-step-weight-reads) | [08 §16.6](08-evaluation.md#166-extended-memory-accounting) |
| Traffic-weighted vs pool mean | [06 §14.4](06-inference-and-decoding.md#144-94s-favourable-property-is-now-a-learned-outcome-not-a-guarantee) | [08 §16.5](08-evaluation.md#165-expert-utilization-jointly-with-precision) |
| v2 measurement gates | [06 §14.6](06-inference-and-decoding.md#146-measurement-gates) | — |
| What may not be claimed (v2) | [06 §14.7](06-inference-and-decoding.md#147-what-may-not-be-claimed) | — |

---

*End of the MoMQGE documentation set. Any change to*
[`mixed_precision_moe_design.md`](../mixed_precision_moe_design.md) *must be reflected here in the same
commit.*
