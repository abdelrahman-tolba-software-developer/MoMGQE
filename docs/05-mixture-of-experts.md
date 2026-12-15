# 05 — Mixture of Experts

Conditional computation, routing, and load balancing — and the specific way MoMQGE combines a
**global router** over a **heterogeneous-precision expert pool**. This is the document that carries
most of the research risk in the design.

**Prerequisites:** [Document 01 §8–9](01-architecture-overview.md#8-feed-forward-networks-and-swiglu).
**Related:** [04 §8](04-mixed-precision-and-quantization.md) for the expert quantizers;
[08 §5](08-evaluation.md) for the routing telemetry that tests H2.

---

## Table of contents

1. [Conditional computation: the idea](#1-conditional-computation-the-idea)
2. [Anatomy of an MoE layer](#2-anatomy-of-an-moe-layer)
3. [Router architectures](#3-router-architectures)
4. [Top-k selection and gate renormalization](#4-top-k-selection-and-gate-renormalization)
5. [Expert capacity and token dropping](#5-expert-capacity-and-token-dropping)
6. [Load balancing: the auxiliary loss](#6-load-balancing-the-auxiliary-loss)
7. [Precise-group starvation: the MoMQGE-specific risk](#7-precise-group-starvation-the-momqge-specific-risk)
8. [Dispatch: from routing decisions to expert execution](#8-dispatch-from-routing-decisions-to-expert-execution)
9. [Routing telemetry](#9-routing-telemetry)
10. [MoMQGE against its precedents](#10-momqge-against-its-precedents)
11. [Failure modes](#11-failure-modes)
12. [Ablations and what each would show](#12-ablations-and-what-each-would-show)
13. [v2: MLP router and precision-decoupled routing (proposed)](#13-v2-mlp-router-and-precision-decoupled-routing-proposed)
14. [Checklist](#14-checklist)

---

## 1. Conditional computation: the idea

### 1.1 Beginner framing

A dense Transformer applies the **same** feed-forward network to every token. "The" and "quantum"
and "7" all pass through identical weights. That is wasteful in a specific sense: language contains
radically different kinds of computation, and one network must average over all of them.

A Mixture-of-Experts replaces the single FFN with **many** FFNs (the experts) plus a small **router**
that decides, per token, which experts to use.

```
dense:       every token  ->  FFN                       1 network,  always active
MoE:         every token  ->  router -> pick k of E  ->  experts     E networks, k active
```

### 1.2 The two savings, and why only one is real for memory

| Quantity | Dense FFN | MoE with `E` experts, top-`k` | Saving |
|---|---|---|---|
| **Compute per token** | `1 * FFN` | `k * FFN` | Only if `k < E`; MoE keeps this small |
| **Resident parameters** | `1 * FFN` | `E * FFN` | **Negative** — MoE uses *more* memory |

This is the point the manuscript opens with, and it is worth internalizing because it inverts the
usual intuition:

> Sparse activation can keep the number of executed feed-forward parameters modest, but it does not
> remove the storage cost of the complete expert pool.

MoE **buys capacity with memory**. An 8x-expert MoE has roughly 8x the FFN parameters of a dense
model with the same per-token compute. That is a good trade when parameters are cheap and compute is
expensive — the regime MoE was designed for, at datacenter scale.

**MoMQGE inverts the trade.** It asks: can we get the capacity of many experts *without* the memory
cost, by making most of them extremely cheap to store? Ternary experts are ~5x smaller than INT8 and
~10x smaller than FP16. So MoMQGE's expert pool costs roughly what a dense FFN pool of similar count
would cost in FP16 — but has many more experts.

```
per-expert serialized cost, d = 256, d_ff = 512, 393,216 params:

FP16    :  786,432 bytes   |################################
INT8    :  393,216 bytes   |################
INT4    :  196,608 bytes   |########
ternary :   98,304 bytes   |####      (INT2 packed)
```

At `E = 10`, MoMQGE's per-layer expert pool is `2 * 393,216 + 8 * 98,304 = 1.57 MB` — comparable to
**two** FP16 experts, while providing ten.

### 1.3 What MoE does not solve

- **Total memory.** It increases it, unless experts are made cheap (MoMQGE's move).
- **Latency variance.** Different tokens route to different experts, so execution time is
  data-dependent. Batching across experts is the mitigation (§8).
- **Training instability.** Routers can collapse; experts can starve; the auxiliary loss introduces a
  second objective that can fight the first (§6, §11).
- **Load imbalance across devices.** In expert-parallel deployments, uneven routing produces uneven
  device utilization ([Document 07 §5](07-scaling-and-parallelism.md)).

---

## 2. Anatomy of an MoE layer

### 2.1 Components

```
                        h1n  [N, d]     (normalized hidden states, N = B*T tokens)
                          |
              +-----------+-----------+
              |                       |
              v                       v
      +---------------+       (broadcast to all experts)
      |    ROUTER     |
      |  W_r [d, E]   |       <- FP16 in MoMQGE, never quantized
      +-------+-------+
              |
              |  logits [N, E]
              v
         softmax over E
              |
              |  p [N, E]
              v
         top-k selection
              |
     +--------+---------+
     |                  |
  indices [N,k]     probs [N,k]
     |                  |
     |                  v
     |            renormalize  -> g [N,k]  (rows sum to 1)
     |
     v
  DISPATCH: group tokens by selected expert
     |
     +---> expert 0 : tokens T_0  -> outputs [n_0, d]
     +---> expert 1 : tokens T_1  -> outputs [n_1, d]
     +---> ...
     +---> expert 9 : tokens T_9  -> outputs [n_9, d]
     |
     v
  SCATTER + WEIGHTED SUM
     |
     v
      y [N, d]  =  sum over the k selected experts of  g * expert_output
     |
     v
   h2 = h1 + y      (FP16 residual add)
```

### 2.2 MoMQGE's instantiation

| Element | Value | Note |
|---|---|---|
| `E` | 10 | 2 precise + 8 ternary |
| `k` | 2 | Global across both groups |
| `d` | 256 | Router input dimension |
| `d_ff` | 512 | Identical for all 10 experts |
| Router dtype | FP16 | 2,560 parameters per layer |
| Expert 0, 1 | INT8 SwiGLU | Per-output-channel weight scales |
| Experts 2–9 | Ternary SwiGLU | Per-tensor abs-mean weight scales |
| Activations | Per-token INT8 | **Same quantizer for both groups** |
| Gate aggregation | FP16 | Renormalized to sum to 1 |
| Capacity limit | **None specified** | See §5 |

### 2.3 The structural novelty

Standard MoE treats all experts as interchangeable. MoMQGE's experts are **not** interchangeable: they
differ in representation capacity by roughly 68x in per-weight RMS error
([Document 04 §11.3](04-mixed-precision-and-quantization.md#113-ternary-abs-mean)).

Yet the router is **global and unaware of this**. It sees 10 identical-looking logit slots. Nothing in
the architecture tells it that slots 0–1 are precise and slots 2–9 are coarse. Any differentiated use
of the two groups must be **learned from the training signal alone**.

That is simultaneously the elegance and the risk of the design. It is elegant because it introduces
no hand-crafted prior. It is risky because there is no mechanism guaranteeing the desired behaviour
emerges — hence RQ2 and H2, and hence §7 below.

---

## 3. Router architectures

### 3.1 The linear softmax router (MoMQGE's choice)

The simplest and most common:

```
logits = h W_r          W_r ∈ R^{d x E}
p      = softmax(logits)
```

One matmul, `d * E` parameters. At `d = 256`, `E = 10` this is 2,560 parameters — 0.065% of one
expert. The router is essentially free, which is why quantizing it makes no sense
([Document 04 §10.2](04-mixed-precision-and-quantization.md#102-the-router-fp16-and-why-not-quantized)).

Properties:

- **Differentiable** in `W_r` through the softmax, so it trains by gradient descent alongside
  everything else.
- **Non-differentiable** through the top-k selection (a discrete argmax). The gate weights `g` carry
  gradient to `W_r` for the *selected* experts only. Unselected experts' logits receive gradient only
  through the softmax normalization and through the auxiliary balance loss.
- **Stateless.** No memory of previous tokens' routing. Each token is routed independently.

> **v2 note (proposed).** §3.1 describes the v1 router, which is the **Baseline**. **MoMQGE-LP (v2)**
> replaces this single linear projection with an independent MLP classifier
> `d -> 256 -> 128 -> E` that returns logits. Everything downstream — softmax, global top-K, gate
> renormalization, dispatch, aggregation — is unchanged. See
> [§13](#13-v2-mlp-router-and-precision-decoupled-routing-proposed). The "router is essentially free"
> argument above does **not** survive into v2: the MLP router is 39x larger.

### 3.2 Router variants in the literature

| Router | Mechanism | Trade-off |
|---|---|---|
| **Linear softmax** | As above | Simple, effective, the default |
| **Noisy top-k** | Add Gaussian noise to logits before selection: `logits + eps * softplus(h W_noise)` | Encourages exploration early in training, reducing collapse; noise anneals. Adds a parameter matrix |
| **Hash routing** | Fixed random assignment by token id | Zero parameters, zero learning; used in some efficient designs. Cannot adapt |
| **MLP router** | Multi-layer router | More expressive routing decisions; more parameters; more prone to overfitting the routing |
| **Two-stage / hierarchical** | First pick a group, then pick within the group | Guarantees group traffic. **Explicitly reserved for ablation in MoMQGE, not the baseline** (§6 of the manuscript) |
| **Expert-choice routing** | Experts choose their top-`n` tokens rather than tokens choosing experts | Perfect load balance by construction; changes the compute per token and complicates causal inference |

MoMQGE uses plain linear softmax with top-2. **Noisy top-k is the most natural first ablation** if
collapse or starvation appears, since it directly addresses the exploration failure without changing
the architecture.

### 3.3 Router input: what to normalize

The spec computes router logits from `RMSNorm(h1)` — the same normalized input the experts see. This
is the right choice:

- The router's decision is scale-invariant per token, so a token with a large residual-stream
  magnitude does not automatically dominate the logits.
- The router and the experts see the same representation, so the router's decision is about *content*
  rather than *magnitude*.

An alternative would be to route on the un-normalized `h1`. That would let magnitude influence
routing, which could be useful (large-magnitude tokens may be "harder") or harmful (a few outlier
tokens dominate). Not in the baseline.

### 3.4 Router precision and selection stability

The router is FP16. Selection is `argmax` over 10 values. Two logits that are close together can swap
under FP16 rounding:

```
FP16 spacing near 1.0 is ~9.8e-4
If logits are 2.0000 and 2.0005, FP16 cannot distinguish them -> the selection is arbitrary
```

How often this matters depends on the logit distribution. Early in training, logits are near-uniform
and **many** tokens have ambiguous top-2 boundaries — the selection is essentially random, which is
fine. Late in training, a well-specialized router has confident logits and few ties.

The risk is in the middle: a router that is *nearly* specialized makes unstable decisions, and the
gradient signal through those decisions is noisy. Two mitigations, both optional:

- Compute router logits in **FP32** while keeping the weight FP16. Cheap (2,560 params) and removes
  the tie ambiguity. A reasonable numerical ablation.
- Log the **margin** between the 2nd and 3rd ranked logits (§9). A small margin distribution indicates
  unstable selection and is diagnostic.

---

## 4. Top-k selection and gate renormalization

### 4.1 Selection

```
p        = softmax(logits)                     [N, E]
topk_p, topk_idx = top_k(p, k=2)               [N, 2] each
```

The selection is over the **combined pool of ten**, per the spec: "top-2 selection is global across
both precision groups." Three outcomes are possible per token:

| Outcome | Probability under uniform routing | Meaning |
|---|---|---|
| Two precise (both from {0,1}) | `C(2,2)/C(10,2) = 1/45 ≈ 2.2%` | Token uses only INT8 experts |
| One precise, one ternary | `2*8/45 = 16/45 ≈ 35.6%` | Mixed |
| Two ternary | `C(8,2)/45 = 28/45 ≈ 62.2%` | Token uses only ternary experts |

Under a perfectly uniform router, the precise group would receive
`(2*2.2% + 1*35.6%) / 2 = 20%` of assignments — exactly its share of expert count (2/10). This is the
**null expectation** against which H2 is tested. Any deviation from 20% is evidence of learned
allocation; the *direction* and *input-dependence* of the deviation is what H2 actually predicts.

### 4.2 Why renormalize

Softmax over all `E = 10` experts produces probabilities summing to 1. Selecting two of them leaves a
partial sum, e.g. `0.3 + 0.2 = 0.5`. Without renormalization, the MoE output would be scaled by 0.5 —
a **systematic down-weighting** of the entire sublayer that varies per token depending on how confident
the router is.

Consequences of not renormalizing:

- The effective magnitude of the MoE contribution to the residual stream becomes router-confidence
  dependent, coupling the residual scale to a quantity that changes throughout training.
- Early in training (uniform router), every token's output is scaled by ~0.2, making the MoE sublayer
  nearly a no-op — which slows learning dramatically.
- At inference, a token whose top-2 happens to have low probability gets a weak update for no
  principled reason.

Renormalization decouples these:

```
g[n, j] = topk_p[n, j] / sum_j topk_p[n, j]        for j in {0, 1}
```

Now `g` sums to 1 and the MoE output is a proper convex combination of expert outputs, regardless of
router confidence. **MoMQGE specifies this** (§6: "The selected gate weights are renormalized").

### 4.3 Renormalization and gradient flow

Renormalization changes the gradient the router receives. With renormalization:

```
d y / d p_e   involves the ratio, so increasing p_e for a selected expert increases its gate weight
              but also increases the denominator, partially offsetting it
```

A subtle effect: renormalization makes the gate weights depend only on the **relative** probabilities
of the selected experts, not their absolute values. The router can therefore increase all logits
uniformly with no effect on the output — a **gauge freedom**. This means router logit magnitudes are
unconstrained and can drift upward without bound. Weight decay on the router (or logit clamping) is
the usual control. **Log router logit magnitude** (§9) to detect drift.

### 4.4 `k = 2`: why not 1 or 4

| `k` | Compute per token | Specialization pressure | Gradient sparsity | Notes |
|---|---|---|---|---|
| 1 | Lowest | Highest — experts must be decisive | Extreme; only one expert learns per token | Harder to train; stronger collapse risk |
| **2** | Moderate | Moderate | Moderate | **MoMQGE's choice**; the standard for most LLM MoEs |
| 4+ | Higher | Lower — experts overlap more | Less sparse | Approaches dense behaviour; loses the capacity benefit |

`k = 2` is a reasonable default and matches the broader literature. It is held **constant across all
variants** per the spec, which is what makes the active-parameter comparison fair.

An important interaction with MoMQGE: with `k = 2` and only 2 precise experts, the *maximum* fraction
of tokens that can use exclusively precise experts is bounded, and the precise group can serve at most
`2 * N` assignments out of `2 * N` total — i.e. 100% in principle. There is no structural ceiling
preventing precise-group dominance. That is why **overload** is a risk alongside starvation (§7).

---

## 5. Expert capacity and token dropping

### 5.1 The concept

A **capacity factor** `C` bounds how many tokens an expert may process:

```
capacity_e = C * (N * k / E)          # C=1.0 means the expert's fair share
```

Tokens routed to an expert beyond its capacity are **dropped** — they bypass the MoE sublayer entirely
and pass through the residual unchanged.

### 5.2 Why capacity exists at all

Three reasons, in increasing order of importance at scale:

1. **Static tensor shapes.** Without a capacity bound, the number of tokens per expert varies per
   batch, preventing a single dense batched matmul. With a bound, the dispatch buffer is
   `[E, capacity, d]` — a fixed shape.
2. **Load-balance enforcement by construction.** Dropping tokens from overloaded experts creates a
   gradient pressure (dropped tokens contribute no expert output, so their loss is higher) that
   discourages overload.
3. **Device memory bounds** in expert-parallel deployment.

### 5.3 MoMQGE's choice: no capacity factor

**The manuscript does not specify a capacity factor or token dropping.** The reference implementation
described in §10 "may loop over experts and gather the tokens assigned to each expert" — a
variable-shape approach with **no dropping**.

This is the right choice for the prototype, and the reasoning is worth stating:

| Consideration | Verdict |
|---|---|
| Token dropping discards training signal | Bad at prototype scale, where every token matters |
| Dropping introduces a second hyperparameter (`C`) that interacts with `lambda_balance` | More tuning surface for a small experiment |
| Variable-shape gather is fine when the implementation is a Python loop anyway | No cost at `E = 10`, `N` in the thousands |
| Load balance is already handled by the auxiliary loss | Dropping would be redundant |
| Grouped-GEMM optimization requires fixed shapes | Only relevant for a production implementation (§8) |

**But it must be reported as a deviation from common MoE practice**, and it has one consequence worth
naming: without capacity enforcement, an expert *can* receive 100% of tokens. The auxiliary loss
discourages this but does not prevent it. The telemetry in §9 is the only safeguard.

If a later implementation moves to grouped GEMM, a capacity factor becomes necessary, and `C` becomes
a new hyperparameter that must be identical across variants.

### 5.4 What dropping would mean for the precise group

A subtle interaction worth flagging for the ablation. If a capacity factor were introduced with
`C = 1.0`, the precise group's capacity would be `2 * (N * 2 / 10) = 0.4 N` assignments — 20% of
total assignments, matching its expert-count share. If the router *wanted* to send more than 20% of
tokens to the precise group, the excess would be dropped.

**A capacity factor would therefore structurally cap the precise group's influence at its expert-count
share**, which would prevent the very specialization H2 predicts. If capacity is ever introduced, the
precise group would need a **higher** capacity factor than the ternary group — a design change that
would have to be justified and applied consistently.

This is a good example of how an apparently neutral systems optimization can silently invalidate a
scientific hypothesis.

---

## 6. Load balancing: the auxiliary loss

### 6.1 The failure it prevents

Without any balancing pressure, MoE routers reliably collapse. The mechanism is a **positive feedback
loop**:

```
1. By random init, expert e gets slightly more traffic
2. More traffic -> more gradient updates -> e becomes better at those tokens
3. A better e wins more top-k selections
4. back to 1, amplifying

Meanwhile:
5. Under-selected experts get almost no gradient
6. They stay near initialization and become useless
7. They are selected even less
8. Eventually: one expert handles everything, E-1 are dead
```

This is **rich-get-richer dynamics**, and it destroys the capacity benefit that motivated MoE in the
first place.

### 6.2 The MoMQGE formulation

From manuscript §6.1:

```
frac_e = (number of top-k assignments to expert e in the batch) / (total assignments in the batch)
prob_e = mean over all tokens of  p[token, e]        (the full softmax probability, not just selected)

L_balance = E * sum over e of  frac_e * prob_e        where E = 10

L_total = L_CE + lambda_balance * sum over layers of L_balance^(l)
lambda_balance = 0.01
```

### 6.3 Why this particular form works

The product `frac_e * prob_e` is the key. Each factor alone would fail:

- **`sum frac_e^2`** (a variance-style penalty on assignments) is not differentiable — `frac_e` comes
  from a discrete count of argmax selections. No gradient reaches the router.
- **`sum prob_e^2`** is differentiable but ignores what actually happened; the router could push
  probabilities toward uniform while still making peaked selections.
- **The product** is differentiable *through `prob_e`* while being *modulated by the realized
  assignment fraction `frac_e`*.

The gradient with respect to router logits flows through `prob_e`:

```
d L_balance / d prob_e  =  E * lambda * frac_e
```

So an expert that received a **large** `frac_e` gets a **large** gradient pushing its `prob_e` down.
An expert that received almost nothing gets almost no penalty. This is exactly the corrective
pressure needed: it targets the winners, not the losers.

### 6.4 Behaviour at the extremes

| Routing state | `frac_e` | `prob_e` | `L_balance` |
|---|---|---|---|
| Perfect collapse (expert 0 takes all) | `[1, 0, ..., 0]` | `[1, 0, ..., 0]` | `10 * (1*1) = 10.0` |
| Perfectly uniform | `[0.1]*10` | `[0.1]*10` | `10 * 10 * (0.1*0.1) = 1.0` |
| MoMQGE null (uniform, k=2) | `[0.1]*10` | `[0.1]*10` | **1.0** |

So `L_balance = 1.0` is the **balanced floor** and `10.0` is the **collapsed ceiling**. Per layer. With
4 layers, the total balance term ranges from 4.0 to 40.0, and at `lambda = 0.01` it contributes
**0.04 to 0.40** to `L_total`.

Compare with `L_CE`, which starts at `log(V) ≈ 9.0` and ends perhaps around 2.0–3.0. So the balance
term is **1–20% of the total loss**. That is a meaningful but not dominant pressure — the `0.01`
coefficient is reasonably chosen as a starting point, and the manuscript correctly labels it
"a starting value to tune, not a validated optimum."

### 6.5 The `E`-scaling confound across variants

This is a real and easily-missed problem, flagged in
[Document 03 §5.4](03-training-pipeline.md#54-the-total-momqge-objective).

`L_balance = E * sum_e frac_e * prob_e`. The leading `E` is what makes the balanced floor equal 1.0
regardless of expert count:

```
uniform: frac_e = prob_e = 1/E
L_balance = E * E * (1/E * 1/E) = 1        <- independent of E, by design
```

So the *loss value* is normalized. But the **gradient pressure per expert** is not:

```
d L_balance / d prob_e = E * frac_e
```

At uniform routing, `frac_e = 1/E`, so the gradient is `E * (1/E) = 1` per expert — also normalized.

However, the **total gradient across the router** scales with `E`, because there are `E` terms:

```
sum over e of |d L_balance / d prob_e|  =  E * 1  =  E
```

Variant A has `E ≈ 16`, variant B has `E = 8`, variant C has `E = 10`. At the same `lambda_balance`,
**the total balancing pressure on the router differs by a factor of 2 between A and B.** This is a
genuine confound in the matched comparison.

Options, all of which must be disclosed:

| Option | Effect |
|---|---|
| Keep `lambda = 0.01` everywhere | Simplest; pressure scales with `E`; variant A's router is pushed harder toward uniformity than variant B's |
| Set `lambda_variant = 0.01 * 10 / E_variant` | Equalizes total pressure across variants; a defensible normalization |
| Tune `lambda` per variant with a symmetric sweep | Most rigorous; most expensive; consistent with the per-variant LR sweep the spec already requires |

Recommendation: **the third**, treated exactly like the learning-rate sweep — a disclosed symmetric
protocol. If cost forbids it, the second, with the deviation from spec documented.

### 6.6 Alternative balancing formulations

Worth knowing for the ablation table:

| Formulation | Formula | Property |
|---|---|---|
| **Switch Transformer** (MoMQGE's) | `E * sum frac_e * prob_e` | Differentiable via `prob_e`; targets winners |
| **Coefficient of variation** | `(std(load_e) / mean(load_e))^2` | Scale-free; less standard |
| **Entropy maximization** | `-H(mean_batch p)` | Pushes the *average* distribution toward uniform; does not directly address realized assignments |
| **Expert-choice routing** | Experts pick top-`n` tokens | Perfect balance by construction; no auxiliary loss needed; changes compute semantics |
| **Group-balanced** | Separate balance terms within the precise group and within the ternary group | Guarantees intra-group balance; **reserved for ablation in MoMQGE** |
| **Two-stage router** | Pick a group, then pick within the group | Guarantees group traffic; **reserved for ablation in MoMQGE** |

The manuscript explicitly excludes the last two from the baseline. That exclusion is correct: if the
architecture *forced* the precise group to receive traffic, then H2 ("the router *learns* to allocate")
would be trivially true by construction and would test nothing.

---

## 7. Precise-group starvation: the MoMQGE-specific risk

This section is the heart of the risk analysis. Manuscript §6.1 and §11 both raise it.

### 7.1 The problem stated

A global balancing loss aims for `frac_e = 1/E = 0.1` for every expert. If it succeeds perfectly, the
precise group receives `2 * 0.1 = 20%` of assignments — its expert-count share. That is the **null
outcome**.

But H2 predicts something *different*:

> routing statistics will show **non-uniform** use of the precise group on exact or code-oriented
> inputs

So the balancing loss and the hypothesis are in **direct tension**:

```
balance loss   wants:  frac_e = 0.1 for all e, uniformly, on all inputs
H2             wants:  frac_precise higher on exact/code inputs, lower on prose
```

Perfect balancing is perfect non-specialization. Some imbalance is *required* for H2 to be true.

### 7.2 How much imbalance is enough

The relevant statistic is not the global precise-group share but its **conditional** value:

```
share_precise(all inputs)        ~ 20% expected under the null
share_precise(exact-task inputs) > 20% would support H2
share_precise(prose inputs)      < 20% would support H2
```

A global average of exactly 20% is **compatible with strong specialization** if the conditional shares
diverge in opposite directions:

```
   exact tokens  (15% of corpus)  ->  precise share 45%
   prose tokens  (85% of corpus)  ->  precise share 15.6%
   weighted average               ->  0.15*45 + 0.85*15.6 = 20.0%
```

**Therefore: reporting only the global share would miss the effect entirely.** The telemetry MUST be
conditioned on input type. This is a concrete, easily-overlooked measurement requirement, and it is
the difference between detecting H2 and falsely concluding it failed.

### 7.3 Starvation

The failure in the other direction: the precise group receives near-zero traffic.

```
mechanism:
1. Ternary experts are 8 of 10; random init already favors them 4:1 in selection count
2. If INT8 experts start slightly worse (e.g. different init effective scale under quantization),
   they win fewer top-2 slots
3. Fewer selections -> fewer gradient updates -> they improve more slowly
4. The feedback loop of §6.1 runs in reverse for the precise group
5. frac_precise -> 0; the two INT8 experts are effectively dead parameters
```

If this happens, **the MoMQGE architecture degenerates into an 8-expert all-ternary model** — that is,
into something very close to baseline A. Variant C would then perform like A while carrying dead INT8
weights, and the experiment would appear to refute H1 when in fact the mechanism was never engaged.

**This is the single most dangerous failure mode in the design**, because it produces a clean-looking
negative result for the wrong reason.

Detection: log `share_precise` from step 0. If it falls below ~5% and stays there, the mechanism is
not engaged. Diagnose *before* reporting a negative result.

### 7.4 Overload

The mirror failure: the precise group receives disproportionate traffic.

```
mechanism:
1. INT8 experts are more expressive, so they fit the training data better early
2. The router learns to prefer them
3. frac_precise rises toward 50-100%
4. The ternary experts are starved instead
5. The memory benefit of the ternary pool is wasted -- you are running an INT8 MoE
   with 8 dead ternary experts
```

This produces a **positive-looking result for the wrong reason**: variant C might beat A and B on exact
tasks simply because it is effectively an INT8 model. The memory-matched comparison would still be
valid on paper, but the *interpretation* — that a small precise reserve helps — would be wrong, because
the reserve is not small in its traffic share.

Detection: `share_precise` well above 20%, especially if it rises monotonically through training.

### 7.5 Mitigations that stay within the baseline

The spec forbids architectural fixes (two-stage router, group balance term) in the baseline. What
remains:

| Mitigation | Within baseline? | Effect |
|---|---|---|
| Monitor and report conditional shares | Yes | Does not fix, but makes the failure visible |
| Tune `lambda_balance` | Yes | Lower `lambda` permits more imbalance, allowing specialization; raises collapse risk |
| Tune router learning rate | Yes | A slower router specializes less aggressively |
| Symmetric expert initialization | Yes | Ensures INT8 and ternary experts start at comparable effective quality, removing the initial asymmetry that seeds starvation |
| Noisy top-k router | Ablation | Encourages exploration, giving the precise group a chance to win early |
| Two-stage router | **Ablation only** | Guarantees group traffic; changes the architecture |
| Per-group balance term | **Ablation only** | Balances within groups; changes the objective |
| Capacity factor per group | **Ablation only** | See §5.4 |

The fourth item deserves emphasis. **The initial effective quality of INT8 vs ternary experts is not
automatically comparable**, because their quantizers behave differently:

- An INT8 expert at init reproduces its latent weights to within ~0.8% RMS error — essentially exact.
- A ternary expert at init reproduces them to within ~54% RMS error — a severe distortion.

So at step 0, the ternary experts' forward functions are **substantially worse approximations** of
their latent weights than the INT8 experts' are. The router will detect this immediately and prefer the
INT8 experts. **Starvation pressure on the ternary group is the natural initial condition, not on the
precise group.**

This reverses the naive intuition in §7.3 and is an important correction: at initialization, the risk
is **ternary starvation and precise overload**, because INT8 experts are simply better at the start.
Over training, the ternary experts' *latent* weights adapt to their coarse quantization grid (that is
the whole point of QAT), and the gap narrows. Whether it narrows enough is an empirical question.

Practical implication: **the routing trace over training is a primary result, not a diagnostic.** A
plot of `share_precise` versus step, showing the initial overload and its relaxation (or not), is one
of the most informative figures the experiment can produce.

### 7.6 What would falsify H2

Per manuscript §8.3:

> If the router does not use the precise group differently from the ternary group, the specialization
> hypothesis is not supported even if the mixed model happens to score better.

Concretely, H2 is falsified if:

- The conditional precise-group share on exact-task inputs is statistically indistinguishable from its
  share on prose inputs, across seeds; **and**
- Router entropy shows no input-dependent structure.

And H1 can still be supported in that case — the mixed model could win on exact tasks simply because
INT8 experts are better, without any learned allocation. That would be a **different and less
interesting** finding, and the manuscript is right to separate the two hypotheses so this distinction
can be made.

---

## 8. Dispatch: from routing decisions to expert execution

### 8.1 The problem

The router produces `[N, k]` indices. The experts are separate weight tensors. Executing them requires
gathering tokens per expert, running each expert on its variable-size batch, and scattering results
back. This is the **least standardized and most performance-critical** part of any MoE implementation.

### 8.2 Strategy 1: Python loop over experts (the reference)

```
y = zeros([N, d])
for e in range(E):
    mask_e   = (topk_idx == e).any(dim=-1)          # [N] boolean
    tokens_e = h1n[mask_e]                          # [n_e, d]
    if n_e == 0: continue
    out_e    = expert_e(tokens_e)                   # [n_e, d]
    gate_e   = gate values for the tokens that selected e
    y[mask_e] += gate_e * out_e
```

| Property | Value |
|---|---|
| Implementation complexity | Trivial |
| Correctness verification | Easy — the control flow is readable |
| Performance | Poor: `E` kernel launches per layer, boolean masking, dynamic shapes |
| Suitable for | **Prototype correctness and quality measurement** — exactly what the spec calls for |
| Suitable for production | No |

The manuscript explicitly sanctions this: *"The initial reference implementation may loop over experts
and gather the tokens assigned to each expert. This is acceptable for validating gradients and outputs
at prototype scale, but it is not a high-performance dispatch strategy."*

### 8.3 Strategy 2: Sort-and-segment (dense-ish)

```
1. Flatten (token, slot) pairs: N*k = 2N assignments
2. Sort assignment indices by expert id -> a permutation
3. Compute segment boundaries: counts per expert, then a prefix sum -> offsets [E+1]
4. Gather tokens in sorted order into a contiguous buffer [2N, d]
5. Run each expert on its contiguous slice (still variable-length, but no masking)
6. Scatter results back through the inverse permutation, weighted by gates
```

Better: one gather, one scatter, contiguous expert inputs. Still `E` separate matmuls of varying size.

### 8.4 Strategy 3: Grouped / batched GEMM

Run all experts' matmuls in **one kernel** that handles a list of `(A_i, B_i)` pairs with different
`A_i` row counts. This is what production MoE implementations use.

| Requirement | Consequence |
|---|---|
| Fixed shapes strongly preferred | Motivates a **capacity factor** (§5) |
| Homogeneous expert dtype strongly preferred | **MoMQGE violates this** — INT8 and ternary experts need different kernels |
| Kernel availability | Grouped GEMM exists in most modern MoE libraries; *mixed-precision* grouped GEMM is much rarer |

For MoMQGE, the practical approach is **two grouped GEMMs per layer**: one over the INT8 experts and
one over the ternary experts, each with its own kernel and accumulation dtype, followed by a merged
scatter. This is exactly the problem MxMoE (manuscript reference [2]) addresses with mixed-precision
GroupGEMM, and it is the principal systems contribution a production MoMQGE would need to make.

### 8.5 Strategy 4: All-to-all for expert parallelism

When experts live on different devices:

```
1. Local routing decisions computed on each device
2. all-to-all: send each token to the device holding its selected expert
3. Local grouped GEMM
4. all-to-all: send results back to the originating device
5. Local weighted aggregation
```

Two all-to-all collectives per MoE layer per forward pass. Cost analysis in
[Document 07 §5](07-scaling-and-parallelism.md). At `E = 10`, `d = 256`, and prototype batch sizes,
expert parallelism is unnecessary — the whole model fits on one device. This is a **scale-up concern
only**.

### 8.6 Dispatch requirements from the spec

Manuscript §10:

> The kernel interface should separate quantization policy from expert dispatch. Each expert should
> expose its precision metadata, weight scales, packed/unpacked representation, and a forward method.
> The dispatcher should be agnostic to whether the selected experts are INT8 or ternary, and the
> aggregator should consume a common FP16 output contract.

This is a clean interface specification. Its content:

```
Expert interface:
    precision        : enum {int8, ternary}
    weight_scales    : tensor(s), shape depends on precision
    weights          : packed or unpacked
    forward(x) -> y  : x is [n_e, d] FP16, y is [n_e, d] FP16

Dispatcher:
    input  : tokens [N, d], indices [N, k], gates [N, k]
    output : aggregated y [N, d] in FP16
    must not branch on expert precision at the call site

Aggregator:
    consumes FP16 expert outputs and FP16 gates
    produces FP16 y
```

The **common FP16 output contract** is what makes precision-agnostic dispatch possible. Both expert
types dequantize internally and emit FP16, so the dispatcher never sees a dtype difference.

### 8.7 Numerical equivalence across strategies

A correctness requirement: **all four strategies must produce bit-identical (or within-FP16-rounding)
outputs for the same inputs.** The reference loop is the ground truth; the optimized strategies are
verified against it. Common sources of divergence:

- Different accumulation order in the scatter (floating-point addition is not associative).
- Gate weights applied before vs after the expert forward (rounding differs).
- Capacity-dropped tokens handled as zeros vs excluded from the buffer.

Include a dispatch-equivalence test in the implementation checks.

---

## 9. Routing telemetry

Everything that must be logged, with the reason. From manuscript §6.1 and §7.4, expanded.

### 9.1 Per-expert statistics

For each layer `l`, each expert `e`:

| Signal | Definition | Detects |
|---|---|---|
| `frac_e` | Assignments to `e` / total assignments | Collapse, starvation |
| `prob_e` | Mean softmax probability for `e` over all tokens | Soft collapse — probability mass without realized assignments, an early warning before `frac` moves |
| `frac_e / prob_e` ratio | Realized vs expected | Whether selection is sharper or flatter than the probability distribution suggests |

### 9.2 Group statistics — the H2 signals

| Signal | Definition | Why it matters |
|---|---|---|
| `share_precise_global` | `frac_0 + frac_1` | Null expectation 20%. Large deviation = something is happening |
| **`share_precise(exact-task tokens)`** | Same, restricted to arithmetic/code tokens | **The primary H2 measurement** |
| **`share_precise(prose tokens)`** | Same, restricted to general-language tokens | The control condition |
| `share_precise_delta` | Difference of the two above | A single scalar summarizing specialization |
| `share_precise(step)` | The global share as a function of training step | Reveals the initial-overload relaxation described in §7.5 |

The conditional shares require **token-type labels at evaluation time**. These labels exist in the
data generator (the exact-task mixture is synthetic, so provenance is known) and must be carried
through the dataset artifact into the telemetry pipeline. **This is a data-plumbing requirement that
must be built deliberately** — it is easy to lose provenance during packing
([Document 03 §3](03-training-pipeline.md#3-from-text-to-token-sequences-packing-and-truncation))
and then discover at analysis time that the conditional shares cannot be computed.

Recommendation: **do not pack exact-task examples into the general stream** (§3.3 of Document 03).
Keep them in separate batches so token provenance is trivially available.

### 9.3 Router health

| Signal | Definition | Interpretation |
|---|---|---|
| Router entropy | `H = -sum_e p_e log p_e`, averaged over tokens | `log(10) = 2.303` = uniform; `0` = fully peaked. Tracks specialization over training |
| Top-2 margin | `p_(2) - p_(3)` — the gap between the selected and first-rejected logit | Small margins mean unstable selection (§3.4) |
| Router logit norm | `||W_r h||` mean magnitude | Detects the gauge drift of §4.3 |
| Co-selection matrix | `E x E` histogram of which expert pairs are selected together | Reveals whether precise experts pair with each other, with ternary experts, or never |

The co-selection matrix is underappreciated. Under `k = 2` with 10 experts there are 45 possible
pairs. A router that always selects `(0, 1)` — both precise experts — is behaving very differently
from one that always selects `(0, 5)`. The **pair distribution** characterizes the routing policy more
completely than the marginal `frac_e`.

### 9.4 Quantization telemetry tied to routing

| Signal | Why |
|---|---|
| Per-expert quantization error `||W_hat - W|| / ||W||` | Whether the ternary experts are adapting their latent weights to the coarse grid over training |
| Per-expert output norm | Whether ternary experts produce comparably-scaled outputs to INT8 experts. A large mismatch means the gate weights must compensate, distorting routing |
| Ternary zero fraction per expert | Detects a dead ternary expert before `frac_e` shows it |

The output-norm signal is important and easy to miss. If ternary experts systematically produce
smaller-magnitude outputs than INT8 experts, the aggregator's weighted sum is dominated by the INT8
experts regardless of gate weight — an **implicit precision preference not visible in the routing
statistics**. RMSNorm before the experts helps equalize inputs but not outputs.

---

## 10. MoMQGE against its precedents

Positioning from manuscript §2, expanded with the architectural specifics.

| System | Expert precision | Precision assignment | Shared full-precision FFN | Router scope | Key difference from MoMQGE |
|---|---|---|---|---|---|
| **MoTE** [1] | Ternary routed experts | Uniform across routed experts | **Yes** — the pretrained dense FFN is retained as a shared expert | Over routed experts only | MoTE keeps a full-precision shared FFN; MoMQGE deliberately does **not**, putting INT8 inside the routed pool instead |
| **MxMoE** [2] | Mixed, per-block | **Learned/searched** from quantization sensitivity and activation frequency | No | Standard | MxMoE *derives* the precision assignment; MoMQGE *fixes* it a priori and tests whether the fixed assignment helps |
| **DynaExq** [3] | Variable at runtime | **Dynamic** — promotes/demotes by expert hotness under a memory budget | No | Standard | Runtime adaptation vs MoMQGE's static, train-time-fixed assignment |
| **DPA-MoE** [4] | Variable chunks per expert | **Dynamic** — allocated from live routing signals | No | Standard | Same dynamic-vs-static distinction |
| **ButterflyMoE** [5] | Ternary substrate | Expert-specific transforms derived from a shared ternary base | Shared substrate | Standard | Attacks memory growth by *parameter sharing*; MoMQGE uses independently parameterized experts to isolate the precision effect |
| **BitNet b1.58** [6] | Ternary, whole model | Uniform | n/a (dense) | n/a | Native ternary LM at scale; motivates the ternary representation but does not mix precisions |
| **BitNet Distillation** [7] | Ternary target | Staged conversion from FP | n/a | n/a | A conversion pipeline; relevant if MoMQGE later up-cycles a dense teacher |
| **MoMQGE** | **INT8 + ternary in one routed pool** | **Static, fixed at construction: 2 precise / 8 ternary** | **No** | **Global over all 10** | The specific untested combination |

### 10.1 The genuine novelty claim

MoMQGE does not claim to invent MoE, ternary quantization, or mixed precision. Its claim, correctly
scoped in §1.2 of the manuscript, is about **the interaction**:

> the interaction between a small, statically precise routed expert pool and a larger ternary routed
> expert pool under one shared router and an equal-memory constraint

Three features distinguish it concretely:

1. **Both precisions are inside the routed inventory.** MoTE's full-precision component is a *shared*
   expert that every token uses; MoMQGE's INT8 experts are *routed*, so the router must learn to
   select them. This makes the allocation question empirical rather than architectural.
2. **The precision assignment is static and a priori.** MxMoE, DynaExq, and DPA-MoE all *derive*
   precision from measured signals. MoMQGE fixes it and asks whether the fixed choice is good. That is
   a simpler question with a cleaner experimental answer.
3. **The router is precision-blind.** Nothing in the routing mechanism knows which experts are
   precise. Specialization must emerge. This is what makes RQ2 a real question rather than a tautology.

### 10.2 The most important contrast: MoTE's shared expert

MoTE retains the pretrained dense FFN as a shared expert that all tokens use, and adds ternary routed
experts on top. Functionally, MoTE's shared FFN plays a role similar to MoMQGE's precise group: it is
the high-fidelity component. The differences:

| | MoTE shared FFN | MoMQGE precise group |
|---|---|---|
| Used by every token? | Yes | No — must be selected |
| Precision | Full (FP16/BF16) | INT8 |
| Count per layer | 1 | 2 |
| Router decision | None | Competes with 8 ternary experts |
| Memory guarantee | Always resident, always used | Resident; usage learned |

**MoMQGE's design is strictly harder and strictly more interesting**: it does not hand the model a
high-precision fallback, it asks whether the model will learn to route to one. If it works, the result
is stronger than MoTE's. If it fails, the failure is informative — it says learned allocation to a
precise reserve does not emerge at this scale, which argues for MoTE-style shared experts instead.

Either outcome is publishable. That is a good property for a research design to have, and it is worth
saying so explicitly in the paper's discussion of risks.

---

## 11. Failure modes

| Failure | Symptom | Mechanism | Detection | Response |
|---|---|---|---|---|
| **Full collapse** | `L_balance → 10`; one `frac_e → 1` | Rich-get-richer (§6.1) | Per-expert `frac` telemetry | Raise `lambda_balance`; check router LR; noisy top-k |
| **Partial collapse** | 2–3 experts take 90% of traffic | Same, slower | Same | Same |
| **Ternary starvation** | `share_precise → 60%+` and rising | INT8 experts are more accurate at init (§7.5) | `share_precise(step)` trace | Expected early; should relax. If not, lower `lambda`, check expert init symmetry |
| **Precise starvation** | `share_precise → <5%` and flat | Balance loss over-suppresses the small group; or ternary experts win on output norm | Same | **Diagnose before reporting a negative H1 result** (§7.3) |
| **No specialization** | Conditional shares equal; entropy flat | The router has no signal, or the task mixture is too weak | Conditional share delta (§9.2) | H2 falsified; report honestly; consider the task-marker diagnostic ablation ([Document 02 §11.2](02-tokenization-and-embeddings.md)) |
| **Unstable selection** | Routing decisions flip between identical inputs | Near-tied FP16 logits (§3.4) | Top-2 margin distribution | FP32 router logits; logit clamping |
| **Router logit drift** | Logit norms grow without bound | Renormalization gauge freedom (§4.3) | Router logit norm | Weight decay on the router; clamping |
| **Output norm mismatch** | Ternary expert outputs much smaller than INT8 | Quantization compresses output scale | Per-expert output norm (§9.4) | Normalize expert outputs, or accept and report |
| **Gate weights degenerate** | `g ≈ [1, 0]` for nearly all tokens | Router overconfident | Gate weight histogram | Entropy telemetry catches it |
| **Dispatch divergence** | Optimized kernel gives different loss than the reference loop | Accumulation order, capacity handling | Equivalence test (§8.7) | Fix the kernel; the loop is ground truth |
| **Gradient starvation of unselected experts** | Some experts' latent weights never change | Correct top-k behaviour, not a bug — but a dead expert is real | Per-expert gradient-norm telemetry | Distinguish "unselected this batch" from "never selected" |

---

## 12. Ablations and what each would show

From manuscript §9, with the interpretive content made explicit.

| Ablation | Values | Question | If the answer is "no difference" |
|---|---|---|---|
| **Precise-group precision** | INT8 vs FP16 vs 4-bit | Is INT8 the right fidelity for the reserve? | INT8 is sufficient — cheaper than FP16, better than 4-bit. A clean result |
| **Precise memory share** | 10%, 25%, 50% | How much high-precision capacity is useful? | The share does not matter, which would undercut the whole allocation premise |
| **Ternary pool size** | 8, 16, 32, 64 at fixed memory | Diminishing returns on cheap capacity? | More experts always help — argues for maximum ternary count |
| **Attention precision** | INT8 vs ternary | Where is the precision floor for shared components? | Ternary attention works — a much more aggressive memory story becomes available |
| **Routing policy** | Global vs two-stage vs per-group balance | Does global routing allocate adequately? | Two-stage wins — H2 is falsified in the sense that *learned* allocation does not emerge, and an architectural guarantee is needed |
| **Aggregation precision** | FP16 vs FP32 accumulation | Is FP16 aggregation numerically adequate? | FP32 wins — a numerical finding, not a precision-allocation finding |

Two ablations the manuscript does not list that would be informative:

| Proposed ablation | Question |
|---|---|
| **LM head precision** (FP16 vs INT8) | The head is the largest single unquantized tensor (§10.5 of Document 04). Quantizing it saves more memory than the entire ternary pool. Is it safe? |
| **Task-marker diagnostic** | With explicit `<arith>` markers, does the router specialize? Separates "cannot learn the mapping" from "the signal is too weak to find" ([Document 02 §11.2](02-tokenization-and-embeddings.md)) |
| **Expert-count-matched dense FFN** | A dense FFN with the same *active* parameter count as 2 experts. Is the MoE structure buying anything at this scale, or would a dense model do as well? |

The third is the most fundamental and the most likely to be asked by a reviewer: **at 25M parameters,
does MoE help at all?** If a dense model of matched active parameters performs comparably, the entire
MoE framing is decorative at this scale. Answering it costs one extra variant and preempts a serious
objection.

---

## 13. v2: MLP router and precision-decoupled routing (proposed)

**Status: PROPOSED.** Not implemented. §1–§12 describe the v1 router and load balancing, which remain
the reference implementation and the **Baseline**. Source:
[`010-update_arch.md`](010-update_arch.md).

### 13.1 The MLP router

v2 replaces the single linear projection of §3.1 with a two-hidden-layer classifier:

```
z1     = GELU( h W1 + b1 )        W1 [d, 256]   b1 [256]
z2     = GELU( z1 W2 + b2 )       W2 [256, 128] b2 [128]
logits = z2 W3 + b3               W3 [128, E]   b3 [E]
```

At `d = 256`, `E = 10`:

```
W1 : 256 * 256 = 65,536      b1 = 256
W2 : 256 * 128 = 32,768      b2 = 128
W3 : 128 *  10 =  1,280      b3 =  10
----------------------------------------------
weights = 99,584     biases = 394     per layer = 99,978
x 4 layers                                total    = 399,912
v1 router: 2,560 per layer, 10,240 total
399,912 / 10,240 = 39.05
```

**This invalidates the "router is essentially free" argument in §3.1.** The v1 router is 0.065% of one
expert; the v2 router is 2.54% of one expert and 1.56% of the whole model. It is also *dense and always
active*, so it is paid on every token at every layer. The full byte accounting is in
[§13.7](#137-memory-and-traffic-consequences) and [Document 01 §13.4](01-architecture-overview.md).

The proposal's own guidance is to start small: "I support using an independent MLP Classifier, but it
doesn't have to be big." The widths `256` and `128` are a starting point, not a derived choice. A
`d -> 64 -> E` router would be `256*64 + 64 + 64*10 + 10 = 16,394 + 650 = 17,044` parameters — 6.7x
the v1 router instead of 39x — and is a legitimate, cheaper point on the same curve. **The router
width MUST be recorded in the run config and held constant across every run in the matrix**; it is a
free parameter of the architecture, not a detail.

### 13.2 Why the router returns logits, not probabilities

The proposal is explicit: "note that we return `logits` and not Softmax directly, because we need them
to compute Top-K and the Routing Loss."

This matters for three concrete reasons:

1. **`L_z` needs the pre-softmax logits.** `logsumexp` over probabilities is identically `0`, so the
   z-loss would be a constant and would train nothing.
2. **Numerical range.** Computing `softmax` then `log` in FP16 loses precision in the tails; keeping
   logits lets the loss work in log-space.
3. **Gauge control.** §4.3 identifies that renormalized gate weights depend only on *relative*
   probabilities, so logits can drift upward without bound. The z-loss (§13.6) is the control, and it
   requires raw logits.

### 13.3 Top-K routing logic

```
probs                  = softmax(logits, dim=-1)          # [N, E]
top_probs, top_indices = topk(probs, k, dim=-1)           # [N, k]
top_probs              = top_probs / sum(top_probs).clamp(min=1e-8)
```

Everything here is **identical to v1** (§4.1–§4.2): global top-K over all `E` experts, never per-group,
followed by renormalization to a convex combination. The `clamp(min=1e-8)` guard on the denominator
is new in the proposal's sketch and is worth keeping — with an MLP router, an early-training step can
produce a near-uniform distribution over a large `E`, and the sum is then far from 1.

`k = 2` remains the starting point, and the proposal is explicit that it is provisional: "Top-2 is
just a starting point. It must be compared against Top-1 under identical training conditions." §4.4's
trade-off table applies unchanged, with one addition: **the MLP router has enough capacity that `k = 1`
is no longer obviously worse.** A linear router with `k = 1` must make a single decisive choice from a
rank-`d` linear score; an MLP router can shape a decision boundary that a linear one cannot. The
`k = 1` vs `k = 2` ablation is therefore *more* informative in v2 than in v1, not less.

**Differentiability is unchanged.** Top-K index selection remains a discrete argmax with no gradient;
gradient reaches the router through the selected gate weights and through the softmax normalization,
exactly as §3.1 describes. The proposal draws the same conclusion: "Top-K selection itself is not
differentiable when the indices change, but the selected weights remain differentiable. Therefore we
will need Warmup or Routing Exploration so that experts are not starved of training at the start."
This is what Stage 1 of the schedule in [Document 03 §14](03-training-pipeline.md) is for.

### 13.4 Precision granularity is per expert, not per token

This is the single most important structural rule in v2, and the proposal states it as a warning:

> **Important:** this does not mean that each expert changes precision according to the token. The
> precision here is a property of the expert at the model level.

```
CORRECT                                   INCORRECT
-------                                   ---------
expert e has ONE precision b*(e)          expert e has precision b(e, t)
for the whole model                       chosen from the current token
-> 1 quantized tensor per expert          -> re-quantize per token
-> packable, deployable                   -> not packable, not deployable
-> E tensors resident                     -> E * N quantizations per step
```

The incorrect column is a *different architecture*, not a variant of v2. It would require
re-quantizing master weights per token, which defeats the entire memory premise, and it would make
"actual model size" unmeasurable. Any implementation in which the effective precision of an expert
varies within a forward pass MUST be rejected as a bug.

The proposal's own example distribution is labelled "Illustrative softmax probabilities, not trained
values" — `Expert 0 -> [0.80, 0.10, 0.07, 0.03]`. These MUST NOT be reported as results.

### 13.5 Decoupling: three rules

The research claim of v2 is that routing and precision are **independent** decisions
([Document 01 §13.2](01-architecture-overview.md)). Three implementation rules enforce it:

1. **The router MUST NOT read the precision controller's state.** No `alpha_e`, no `P(b|e)`, no
   `b*(e)` may enter the router input, its logits, or its losses.
2. **The precision controller MUST NOT read the router's output.** No logits, no gate weights, no
   `frac_e` may enter `P(b|e)`. (`frac_e` may enter `L_budget` as the utilization weight `u_e` — that
   is a *loss* coupling, not an architectural one, and it is disclosed in
   [Document 03 §14.5](03-training-pipeline.md).)
3. **Neither may read the other through the weights.** In particular, no mechanism may be added that
   makes an expert's learned precision influence its routing score, or vice versa.

Rule 3 is the one that is easy to violate accidentally. A natural-looking addition — for example,
adding a term to the balance loss that encourages high-precision experts to receive more traffic —
would silently convert v2 into a coupled architecture and make the research question unanswerable.

### 13.6 Router z-loss

v2 adds a term v1 does not have:

```
L_z = mean( ( logsumexp(z) )^2 )        over all tokens, z = router logits [N, E]
```

Three properties that MUST be understood:

**It cannot fix collapse.** Softmax is shift-invariant: adding a constant `c` to every logit leaves
`p` unchanged but changes `logsumexp(z)` by `c`. So `L_z` is a penalty on the *mean logit level* and
has **zero effect on the routing distribution**. It is a numerical stabilizer, not a balancing term.
Collapsing routers are the job of `L_balance` (§6.2), unchanged.

**It pins the gauge freedom of §4.3.** §4.3 notes that router logit magnitudes are unconstrained and
can drift upward without bound, with weight decay or logit clamping as the usual controls. `L_z` is a
third, smoother control: it drives `logsumexp(z) -> 0` without clamping, so the softmax Jacobian
stays well-conditioned and FP16 top-K ties (§3.4) stay rare.

**Its scale at initialization is large.** With all-zero logits:

```
logsumexp(0, ..., 0) over E = 10  =  ln(10)  =  2.3026
L_z = 2.3026^2 = 5.302
```

For comparison, `L_balance` at perfect balance is `1.0` per layer (§6.4). So an unweighted `L_z` would
be ~5x the balanced floor of a single layer's balance term, and ~1.3x the balanced floor of all four
layers combined (`4.0`). `lambda_z` MUST be set well below `lambda_balance = 0.01` or the z-loss will
dominate the objective and simply flatten every logit toward a constant, which is a *degenerate*
router. **The proposal does not give a value for `lambda_z`; choosing it is a blocking decision.**

**It matters more in v2 than in v1.** The MLP router has 39x the parameters of the linear router and
a nonlinearity, so logit inflation is a larger risk, and the FP32-logits mitigation of §3.4 now costs
39x more (`799,824 B` instead of `20,480 B` — still small in absolute terms, but no longer free).

### 13.7 Memory and traffic consequences

Per [README §7](README.md), derived rather than asserted. FP16 router weights, 2 B per parameter:

```
v1 router, 4 layers : 10,240  * 2 B =  20,480 B = 0.020 MB
v2 router, 4 layers : 399,912 * 2 B = 799,824 B = 0.800 MB
delta                              = 779,344 B = 0.779 MB
```

Against the v1 serialized total of ~19.9 MB and the cheapest v1 decode-step traffic of ~10.0 MB:

```
779,344 / 19,900,000 = 3.92%    of serialized model size
779,344 / 10,047,000 = 7.76%    of cheapest per-step weight traffic
```

The router is **dense**: every token at every layer pays it, unlike the experts, which are 2-of-10
sparse. So this 0.779 MB is not a capacity cost that can be amortized — it is added to every decode
step, unconditionally. It MUST appear in the per-step weight-read table in
[Document 06 §14](06-inference-and-decoding.md) and in the memory report in
[Document 08 §16.6](08-evaluation.md).

### 13.8 Dispatch across four precisions

v1 needs two kernels (§12.4 of [Document 04](04-mixed-precision-and-quantization.md)): INT8 and
ternary. v2 needs up to **four**: `ternary`, `int2`, `int4`, `int8`.

Two consequences the proposal does not state:

- **`ternary` and `int2` share a container width but MUST NOT share a kernel.** Both pack into 2 bits
  per weight, so a naive implementation will treat them as the same format. They are not: ternary has
  3 symbols with an **abs-mean per-tensor** scale, `int2` has 4 symbols with an **abs-max-derived
  per-output-channel** scale ([Document 04 §14.3](04-mixed-precision-and-quantization.md)). A single
  kernel handling both would have to branch on the scale convention, which is exactly the per-element
  branching that makes packed kernels slow.
- **Grouped-GEMM fragmentation worsens.** With `k = 2` and `E = 10`, each expert sees ~20% of tokens
  (§12.4). Splitting those 10 experts across up to 4 precision buckets gives up to 4 grouped GEMMs,
  each smaller than either of v1's two. Launch overhead dominates harder, not less. This is an
  argument for the router width staying small and for `E` not growing, and it should be stated as a
  known cost rather than discovered later.

### 13.9 Telemetry additions

v1's §9 telemetry list is unchanged and MUST still be collected. v2 adds:

| Metric | Definition | What it diagnoses |
|---|---|---|
| `precision_dist[e]` | `P(b\|e)` for each expert `e`, all 4 entries | What the learner is choosing |
| `precision_entropy[e]` | `H_e = -sum_b P(b\|e) log P(b\|e)` | How *decided* the choice is; max `ln 4 = 1.386` |
| `alpha_drift[e]` | `\|\|alpha_e(t) - alpha_e(0)\|\|` | Whether the controller is still moving |
| `budget_value` | `sum_e u_e B_e` | The quantity `L_budget` penalizes |
| `L_z` | the z-loss value | Logit inflation |
| `L_balance` at step 0 | — | See below |

Two of these deserve comment.

**`precision_entropy` is not `router_entropy`.** Router entropy is over `E = 10` experts and has a
maximum of `ln 10 = 2.303`; precision entropy is over 4 choices and has a maximum of `ln 4 = 1.386`.
They are different quantities over different axes and MUST NOT be plotted on the same axis or compared
numerically. A low precision entropy means "the controller has decided"; it does **not** mean "the
controller is confident in a good choice" — precision collapse (every expert choosing INT8) also
produces low entropy.

**`L_balance` at step 0 differs between Baseline and E1.** At uniform routing, `L_balance = 1.0` per
layer (§6.4). A linear router at standard initialization is close to uniform; an MLP router with two
GELU layers is not, so its step-0 `L_balance` will exceed `1.0`. This is a *diagnostic*, not a
failure — but it means the two runs do not start from comparable balance losses, and the difference
MUST be logged rather than attributed to the architecture after the fact.

### 13.10 Failure modes specific to v2

| Failure | Mechanism | Detection | Mitigation |
|---|---|---|---|
| **Router overfitting** | 99,978 parameters routing a 25M model trained on 200K Stories; the MLP can memorize token→expert mappings instead of learning content-based routing | Train-vs-val routing agreement; `frac_e` distribution differing sharply between train and val | Smaller router width (§13.1); noisy top-k (§3.2); hold the width constant across runs |
| **Precision collapse** | Every expert selects INT8 because it is the most accurate | `precision_dist` concentrated on `int8`; `budget_value` far above `B_target` | `L_budget` weight; temperature schedule; hard cap as ablation |
| **Expert collapse** | Router sends everything to one expert | `frac_e`, `L_balance` near ceiling `10.0` | `L_balance`, unchanged from v1 |
| **Gradient starvation** | Experts receive no gradient because they are never in the top-2 | Per-expert gradient norm; distinguish "unselected this batch" from "never selected" (v1 §9 rule) | Stage 1 warmup without relying on top-K alone |
| **Precision starvation** | In hard mode, only the argmax branch is evaluated, so the other three `alpha_e` entries freeze | `alpha_drift[e]` flat for unselected `b` | Stage-4 fine-tune; do not read `alpha_e` after hardening as if it were still learning |
| **Soft-to-hard gap** | Good soft-mixture results vanish after hard selection | `gap = L_val(hard) - L_val(soft)` | Stage-4 fine-tune; report `recovery` |
| **Coupling violation** | An implementation lets routing and precision influence each other | Code review against the three rules in §13.5 | Reject the run |
| **z-loss domination** | `lambda_z` too large flattens every logit toward a constant, producing a degenerate uniform router | `L_z` value; router entropy pinned at `ln 10`; `L_balance` stuck at `1.0` | Set `lambda_z` well below `lambda_balance`; anneal |

---

## 14. Checklist

Items marked **[v2]** apply to the proposed MoMQGE-LP variant only. The v1 Baseline MUST satisfy the
unmarked items and MUST NOT be modified to satisfy the **[v2]** ones.

**Structure**

- [ ] `E = 10` experts per layer: indices 0–1 INT8, indices 2–9 ternary.
- [ ] All experts have identical topology: SwiGLU, 3 projections, `d_ff = 512`, no biases.
- [ ] All experts use the **same** per-token INT8 activation quantizer.
- [ ] Only the weight representation differs between groups.
- [ ] `k = 2`, constant across all variants.
- [ ] No capacity factor and no token dropping in the baseline; documented as a deviation from common
      practice, with the consequence (§5.4) noted.

**Router**

- [ ] Single linear FP16 router, `W_r ∈ R^{256 x 10}`, 2,560 parameters per layer.
- [ ] Router input is `RMSNorm(h1)` — the same normalized representation the experts see.
- [ ] Router weight is **not** quantized.
- [ ] Softmax over all 10 experts jointly; top-2 selection is **global**, not per-group.
- [ ] No hard-coded token rules or task classifiers anywhere in the routing path.
- [ ] Selected gate weights renormalized to sum to 1 in FP16.
- [ ] Aggregation is a convex combination in FP16, then added to the residual.

**Objective**

- [ ] `L_balance = E * sum_e frac_e * prob_e` computed per layer, summed over all 4 layers.
- [ ] `lambda_balance = 0.01`, identical across variants.
- [ ] The `E`-scaling confound across variants A/B/C is addressed by a disclosed protocol (§6.5).
- [ ] `L_ce` and `L_balance` logged separately, never only as a sum.
- [ ] Balance loss computed over accumulated statistics when using gradient accumulation.

**Telemetry**

- [ ] `frac_e` and `prob_e` per expert, per layer, per step.
- [ ] `share_precise_global` per step, from step 0.
- [ ] **`share_precise` conditioned on token provenance** (exact-task vs prose) — the primary H2
      measurement.
- [ ] Token provenance preserved through the dataset pipeline so conditional shares are computable.
- [ ] Router entropy per step.
- [ ] Top-2 margin distribution.
- [ ] Router logit norm.
- [ ] Co-selection matrix over expert pairs.
- [ ] Per-expert quantization error, output norm, and ternary zero fraction.
- [ ] Per-expert gradient norms, distinguishing "unselected this batch" from "never selected."

**Dispatch**

- [ ] Reference implementation is the expert loop; treated as ground truth.
- [ ] Experts expose a precision-agnostic interface with a common FP16 output contract.
- [ ] Any optimized dispatch verified numerically equivalent to the reference loop.
- [ ] Mixed-precision grouped GEMM (two grouped GEMMs, one per precision) identified as the
      production requirement.
- [ ] It is documented that the reference loop is not a performance result.

**Risk monitoring**

- [ ] Starvation and overload thresholds defined *before* runs (e.g. `share_precise < 5%` or
      `> 45%` sustained).
- [ ] A negative H1 result is not reported until the routing trace confirms the mechanism was engaged.
- [ ] H1 and H2 evaluated as **separate** claims, per manuscript §8.3.

**v2 router and precision decoupling [v2]**

- [ ] **[v2]** Router is an MLP `d -> 256 -> 128 -> E` with GELU, returning **logits**; softmax is
      applied downstream, never inside the router module.
- [ ] **[v2]** Router width recorded in the run config and **identical across every run** in the
      matrix.
- [ ] **[v2]** Router parameter count `99,978` per layer / `399,912` total, and the `0.779 MB`
      serialized delta reported.
- [ ] **[v2]** Router input is still `RMSNorm(h1)`; unchanged from v1 §3.3.
- [ ] **[v2]** Router weight is **not** quantized, unchanged from v1.
- [ ] **[v2]** Global top-K over all `E` experts; renormalization unchanged; `clamp(min=1e-8)` on the
      denominator.
- [ ] **[v2]** `k = 2` recorded as provisional; a `k = 1` comparison run under identical conditions.
- [ ] **[v2]** **Precision is per expert, model-level.** An implementation in which an expert's
      effective precision varies within a forward pass is a bug and MUST be rejected.
- [ ] **[v2]** The three decoupling rules of §13.5 verified by code review: router does not read
      `alpha_e`/`P(b|e)`/`b*(e)`; controller does not read logits/gates/`frac_e`.
- [ ] **[v2]** No balancing term encourages high-precision experts to receive more traffic.
- [ ] **[v2]** `lambda_z` chosen, recorded, and set **below** `lambda_balance = 0.01`; `L_z` at
      zero-logit reference (`ln 10` squared `≈ 5.302`) logged for scale.
- [ ] **[v2]** It is documented that `L_z` has **zero effect on the routing distribution**
      (softmax shift-invariance) and cannot fix collapse.
- [ ] **[v2]** Step-0 `L_balance` logged for both Baseline and E1, since the MLP router does not
      start near-uniform.
- [ ] **[v2]** `precision_dist[e]`, `precision_entropy[e]`, `alpha_drift[e]`, and `budget_value`
      logged per step.
- [ ] **[v2]** Precision entropy and router entropy reported on **separate axes**, never compared
      numerically (`ln 4 = 1.386` vs `ln 10 = 2.303`).
- [ ] **[v2]** Dispatch supports up to four precision buckets; `ternary` and `int2` do **not** share
      a kernel despite sharing a 2-bit container width.
- [ ] **[v2]** The illustrative distributions in the proposal are **not** reported as results.
