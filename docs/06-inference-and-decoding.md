# 06 — Inference & Decoding

How a trained MoMQGE checkpoint produces text: the two-phase generation process, KV-cache arithmetic
for this specific model shape, decoding strategies, stopping criteria, and the MoE-specific dispatch
complications that arise at inference time.

**Prerequisites:** [Document 01 §4–6](01-architecture-overview.md#4-self-attention-from-first-principles).
**Related:** [05 §8](05-mixture-of-experts.md#8-dispatch-from-routing-decisions-to-expert-execution)
for dispatch; [08 §8](08-evaluation.md) for latency measurement, which is where RQ4 lives.

---

## Table of contents

1. [Why generation is different from training](#1-why-generation-is-different-from-training)
2. [Prefill and decode: the two phases](#2-prefill-and-decode-the-two-phases)
3. [The KV cache](#3-the-kv-cache)
4. [KV-cache arithmetic for MoMQGE](#4-kv-cache-arithmetic-for-momqge)
5. [The autoregressive decode loop](#5-the-autoregressive-decode-loop)
6. [Decoding strategies](#6-decoding-strategies)
7. [Beam search](#7-beam-search)
8. [Stopping criteria](#8-stopping-criteria)
9. [MoE-specific inference behaviour](#9-moe-specific-inference-behaviour)
10. [Batched serving](#10-batched-serving)
11. [Speculative decoding](#11-speculative-decoding)
12. [What fake quantization means for inference measurements](#12-what-fake-quantization-means-for-inference-measurements)
13. [Failure modes](#13-failure-modes)
14. [v2: Inference after hardening (proposed)](#14-v2-inference-after-hardening-proposed)
15. [Checklist](#15-checklist)

---

## 1. Why generation is different from training

### 1.1 The asymmetry

| Property | Training | Generation |
|---|---|---|
| Input | Complete sequence, known in advance | Prefix that grows one token at a time |
| Positions computed | All `T` in parallel, one forward pass | One new position per forward pass (after prefill) |
| Target | Known — the next token in the data | Unknown — the model's own output |
| Parallelism over positions | Full | None |
| Bottleneck | Compute (matmul throughput) | **Memory bandwidth** (weight reads) |
| Batch efficiency | High — large dense matmuls | Low — matrix-vector products |

The last two rows are the crux. A decode step multiplies the full weight matrices by a **single**
token's activation vector. Every weight is read from memory but used exactly once.

```
arithmetic intensity = FLOPs / bytes loaded

training step (batch of N tokens through a [d, d] weight):
    FLOPs  = 2 * N * d * d
    bytes  = d * d * bytes_per_weight
    intensity = 2 * N / bytes_per_weight          -> N is large, so intensity is high
                                                       COMPUTE BOUND

decode step (1 token through a [d, d] weight):
    FLOPs  = 2 * d * d
    bytes  = d * d * bytes_per_weight
    intensity = 2 / bytes_per_weight              -> tiny
                                                       MEMORY BANDWIDTH BOUND
```

### 1.2 Why this matters enormously for MoMQGE

Decode latency is proportional to **bytes of weights read per generated token**. Quantization reduces
exactly that. So a real packed ternary/INT8 MoMQGE should decode substantially faster than an FP16
equivalent — this is the mechanism behind RQ4.

But the reference implementation uses **fake quantization**, where latent FP32 weights are resident and
dequantized on the fly. Its bytes-read-per-token is *higher* than FP16, not lower. So:

> **The fake-quant reference implementation will decode SLOWER than an FP16 model of the same shape.**
> Any measurement taken with it is a quality measurement. It cannot support a latency claim, and
> reporting one would be a category error.

Manuscript H3 states this directly: *"fake-quantization experiments will establish quality trends but
will not, by themselves, demonstrate inference speedups."*

### 1.3 A second-order MoE effect

For an MoE model, bytes-read-per-token depends on **which experts are selected**:

```
MoMQGE, k = 2:
   two ternary experts selected : 2 * 98,304 packed bytes = 196,608 bytes read
   two INT8 experts selected    : 2 * 393,216 bytes       = 786,432 bytes read
   one of each                  :                          = 491,520 bytes read
```

So **routing decisions directly determine per-token memory traffic**, with a 4x spread between the
cheapest and most expensive case. This is a genuinely novel inference property of MoMQGE that neither
a dense model nor a uniform-precision MoE has:

- In a uniform-precision MoE, all experts cost the same bytes; routing affects nothing about memory
  traffic.
- In MoMQGE, a router that sends tokens to INT8 experts makes generation **4x more memory-hungry per
  expert slot** than one that sends them to ternary experts.

Consequences worth stating:

1. **Latency becomes input-dependent in a new way.** Exact-task inputs, if H2 holds and they route to
   INT8 experts, would decode more slowly than prose. The precision reserve costs bandwidth as well as
   bytes.
2. **Average latency depends on the routing distribution**, not just on the architecture. Reporting a
   single latency number without the routing mix is incomplete.
3. **This is a real finding available to the experiment**, and it cuts against the naive story. It
   should be measured and reported honestly: mixed precision buys quality per byte of *storage* but
   not necessarily per byte of *bandwidth*.

---

## 2. Prefill and decode: the two phases

### 2.1 Prefill

Process the entire prompt in **one** forward pass, exactly like a training step:

```
prompt = [t_0, t_1, ..., t_{P-1}]      P tokens

forward pass over all P positions in parallel:
    - attention: full P x P causal score matrix, one batched matmul
    - MoE: all P tokens routed simultaneously -> good expert batch sizes
    - produces: logits for all P positions (only the last is used)
                K, V for all P positions (all are cached)
```

Characteristics: compute-bound, high arithmetic intensity, efficient. The MoE dispatch sees `P` tokens
at once, so experts get reasonable batch sizes and grouped GEMM is effective.

Only `logits[P-1]` is used — it predicts the first generated token. The other `P-1` logit rows are
discarded. Some implementations skip the LM head for all but the last position to save compute.

### 2.2 Decode

Generate one token per forward pass:

```
for step in 1, 2, 3, ...:
    input  : the single most recently generated token  [1, d]
    attention: q [1, d_h] against cached K, V [P+step, d_h]
    MoE:     1 token routed to 2 experts
    output : logits [1, V] -> sample -> next token
    cache:   append the new K, V
```

Characteristics: memory-bandwidth-bound, arithmetic intensity ≈ 1, inefficient. **The MoE dispatch
sees exactly one token**, so each selected expert processes a batch of size 1 — a matrix-vector
product, the least efficient operation available.

### 2.3 The cost split

```
total generation time  =  prefill time  +  (decode time per token) * (tokens generated)

prefill    ~ O(P^2) attention + O(P) through weights     compute bound
decode     ~ O(P) attention per step + O(1) through weights, per step   bandwidth bound
```

For a long prompt and a short completion, prefill dominates. For a short prompt and a long completion,
decode dominates and the per-step weight-read cost is what matters.

For MoMQGE's exact-task evaluation, prompts and completions are both short (an addition problem and
its answer), so **prefill and decode are comparable**, and neither phase's optimization dominates. For
code completion, generation may be longer and decode dominates.

### 2.4 Reporting requirement

Manuscript §8.2 lists "Prefill/decode latency and throughput using real kernels" as a metric, with the
note "Only measured with implemented packed kernels; fake quantization is not a speed result."

So any latency report MUST separate:

| Metric | Definition |
|---|---|
| Time to first token (TTFT) | Prefill latency |
| Inter-token latency (ITL) | Decode latency per token |
| Throughput | Tokens/second, aggregate across a batch |
| End-to-end latency | TTFT + ITL × tokens generated |

Reporting only end-to-end latency hides which phase a change affected. For MoMQGE the interesting
quantity is **ITL**, because that is where weight-read bytes matter most.

---

## 3. The KV cache

### 3.1 The problem it solves

Causal attention at position `t` needs `K` and `V` for all positions `≤ t`. Without a cache, generating
token `t+1` requires recomputing `K` and `V` for all `t` preceding positions — `O(t)` work per step,
`O(T^2)` total, with the entire weight stack re-read `T` times.

```
without cache:  total weight reads for T generated tokens  ~  T * (all weights) * T   = O(T^2)
with cache:     total weight reads for T generated tokens  ~  T * (all weights)       = O(T)
```

The cache converts a quadratic cost into a linear one. It is not an optimization; it is a necessity.

### 3.2 What is cached

Only `K` and `V`. Not `Q` — the query for the current position is computed fresh and used once, then
discarded. Not attention outputs, not expert outputs.

```
per layer, per sequence:
    K cache : [T_generated_so_far, n_heads, head_dim]
    V cache : [T_generated_so_far, n_heads, head_dim]
```

Layout conventions vary (`[B, h, T, d_h]` vs `[B, T, h, d_h]`); the former is better for the attention
matmul, the latter for appending. Paged implementations
([§10.3](#103-paged-attention)) use a blocked layout.

### 3.3 The decode-step attention computation

With a cache, one decode step does:

```
q_t      = W_q x_t                     [1, d_h] per head          <- fresh
k_t, v_t = W_k x_t, W_v x_t             [1, d_h] per head          <- fresh, then appended

K_cache <- concat(K_cache, k_t)         [T, d_h]
V_cache <- concat(V_cache, v_t)         [T, d_h]

scores = q_t @ K_cache^T / sqrt(d_h)    [1, T]                    <- reads the WHOLE cache
attn   = softmax(scores + causal_mask)  [1, T]
out    = attn @ V_cache                 [1, d_h]                  <- reads the WHOLE cache
```

Note: the causal mask is now trivial — the new token attends to everything already cached. No mask
tensor is needed at decode time.

Attention during decode is **also memory-bound**: it reads the entire `K` and `V` cache per step. At
long context this can exceed the weight-read cost.

### 3.4 Cache precision

Standard practice keeps the KV cache in FP16 or BF16. Quantizing it (INT8 or INT4) is a common
inference optimization that halves or quarters cache memory, at some quality cost.

MoMQGE's spec does not address KV-cache precision. Considerations:

| Option | Memory | Risk |
|---|---|---|
| FP16 cache | Baseline | None; consistent with the spec's attention-score precision |
| INT8 cache | Half | `K` was produced from an INT8-quantized projection, so re-quantizing to INT8 compounds error |
| INT4 cache | Quarter | Higher risk; per-head or per-channel scales needed |

Recommendation: **FP16 KV cache in the baseline**, consistent with the spec's insistence that attention
scores and softmax remain in higher precision. KV-cache quantization is a legitimate inference
ablation, but it introduces a new precision variable that is not part of the trained architecture, and
it should not be mixed into the primary memory comparison.

An important note for the memory report: at inference, the KV cache can be a **larger** memory consumer
than the weights for long contexts. Any "deployed memory" figure that reports only weight bytes is
incomplete ([Document 08 §7](08-evaluation.md)).

---

## 4. KV-cache arithmetic for MoMQGE

Concrete numbers for the starter configuration: `L = 4`, `n_heads = 4`, `head_dim = 64`, `T = 256`.

### 4.1 Per-token, per-layer cache size

```
K + V per token per layer = 2 * n_heads * head_dim * bytes_per_element
                          = 2 * 4 * 64 * 2 (FP16)
                          = 1,024 bytes
```

Note that `n_heads * head_dim = d_model = 256`, so this is simply `2 * d_model * 2 bytes = 1,024`.

### 4.2 Full cache for one sequence

```
per layer, full context T = 256 :  256 * 1,024 = 262,144 bytes = 256 KB
all 4 layers                    :  4 * 256 KB  = 1 MB
```

### 4.3 Batched

| Batch size `B` | Total KV cache at `T = 256` |
|---|---|
| 1 | 1.0 MB |
| 8 | 8.4 MB |
| 32 | 33.6 MB |
| 128 | 134 MB |

### 4.4 Comparison with weights

From [Document 04 §9.4](04-mixed-precision-and-quantization.md#94-what-else-occupies-bytes), the
serialized model is ≈ 19.9 MB at `V = 16k`.

```
weights (serialized, packed)     :  19.9 MB   |####################
KV cache (B=32, T=256, FP16)     :  33.6 MB   |##################################
```

**At batch 32 the KV cache exceeds the entire model weight footprint.** This is a general property of
small models at moderate batch sizes and it inverts the usual intuition that weights dominate.

Implications for MoMQGE's memory story:

1. Weight quantization saves ~14 MB versus an FP16 equivalent. Real, but bounded.
2. KV-cache size is unaffected by weight quantization — it depends on `d_model`, `n_heads`, `L`, `T`,
   and `B`, none of which MoMQGE changes.
3. **GQA would cut the KV cache** by the head-sharing factor and is therefore a *larger* memory lever
   than expert quantization at batched inference. But it is not in the baseline
   ([Document 01 §5.3](01-architecture-overview.md#53-common-variants-worth-knowing)).

This should be reported. A reviewer who computes the KV cache will notice that the expert-pool savings
are a minority of total inference memory at any useful batch size.

### 4.5 Active weight reads per decode step

The quantity that determines decode latency (§1.2):

```
always read (shared):
    embedding row           :   256 bytes (INT8, one row gathered)
    attention weights       :   4 * 256 * 256 * 1 byte = 262,144 bytes   x 4 layers = 1.05 MB
    router weights          :   256 * 10 * 2 bytes     =   5,120 bytes   x 4 layers =  20 KB
    norm gains              :   negligible
    LM head                 :   16,000 * 256 * 2 bytes = 8.19 MB        <-- DOMINATES

conditionally read (routed):
    2 ternary experts/layer :   2 * 98,304 = 196,608 bytes  x 4 layers = 0.79 MB
    2 INT8 experts/layer    :   2 * 393,216 = 786,432 bytes x 4 layers = 3.15 MB
```

| Routing case | Expert bytes/step | Total bytes/step |
|---|---|---|
| Both ternary, every layer | 0.79 MB | ~10.0 MB |
| One of each, every layer | 1.97 MB | ~11.2 MB |
| Both INT8, every layer | 3.15 MB | ~12.4 MB |

**The FP16 LM head is 8.19 MB of the ~10 MB total — over 80% of the per-step weight traffic.** The
expert routing variation, which is the entire subject of the design, moves total traffic by only
**±12%**.

This is a striking and important finding available from pure arithmetic, before any experiment:

> At the starter scale with `V = 16k` and an untied FP16 head, **the precision allocation of the expert
> pool is nearly irrelevant to decode latency.** The head dominates.

Two ways to change this, both of which are legitimate and should be considered:

1. **Reduce `V` to 8k.** Head drops to 4.10 MB; total to ~5.9 MB; expert variation becomes ±27% —
   still not dominant but materially more relevant.
2. **Quantize the LM head to INT8.** Head drops to 4.10 MB, saving more than the entire ternary pool.
   This is the ablation proposed in
   [Document 04 §10.5](04-mixed-precision-and-quantization.md#105-lm-head-fp16).

At larger scales the picture inverts: with `d = 4096` and `V = 128k`, the head is 1 GB in FP16 but the
expert pool is tens of GB, so expert precision dominates. **The starter scale's conclusions about
latency do not transfer**, which is exactly the "scale-transfer risk" the manuscript lists in §11.

---

## 5. The autoregressive decode loop

### 5.1 The full loop

```
STATE:
    kv_cache[layer] : (K, V) tensors, initially empty
    generated       : list of token ids
    input_id        : first new token (or the last prompt token)

PREFILL:
    logits = model.forward(prompt_ids, kv_cache=None, use_cache=True)
    # kv_cache now holds K, V for all prompt positions
    next_id = sample(logits[:, -1, :])
    generated.append(next_id)

DECODE:
    while not stopped:
        logits = model.forward([[next_id]], kv_cache=kv_cache, use_cache=True)
        # one token in; kv_cache grows by one position; attention reads the whole cache
        next_id = sample(logits[:, -1, :])
        generated.append(next_id)

OUTPUT:
    detokenize(generated)
```

### 5.2 The forward signature difference

The same model runs in two modes, distinguished by cache state:

| Call | Input shape | Attention behaviour | MoE behaviour |
|---|---|---|---|
| Prefill | `[B, P]` | `P x P` causal matmul; writes `P` cache entries | `B*P` tokens routed; good expert batches |
| Decode | `[B, 1]` | `[1, P+t]` matmul against the cache; writes 1 entry | `B` tokens routed; **expert batch size = B, often 1** |

Both modes must produce **numerically identical** results for the same prefix. This is a correctness
property worth testing explicitly: run prefill over `[t0..t5]` and compare the logits at position 5
against a decode-mode run that generated `t5` from a cache holding `[t0..t4]`. A mismatch indicates a
cache-position or masking bug.

### 5.3 Position tracking

With RoPE, each new token's query and key must be rotated by its **absolute** position, which during
decode is `P + step`. A common bug is to rotate by `step` (relative to the cache start), which
silently degrades quality as generation proceeds. The cached `K` entries are already rotated and must
**not** be rotated again.

With learned absolute position embeddings, the position index is looked up the same way. Either way:
**track the absolute position explicitly and do not derive it from cache length alone** if the cache
can be evicted or windowed.

### 5.4 Context-limit behaviour

When `P + step` reaches the trained context length (256), the model is outside its training
distribution. Options:

| Behaviour | Consequence |
|---|---|
| Continue anyway | Quality degrades; with learned absolute positions there is **no embedding** for position ≥ 256 and the code either crashes or silently wraps |
| Hard error | Safe; prevents meaningless output |
| Sliding window (evict oldest cache entries) | Keeps running but the model loses the prompt; with RoPE, positions become inconsistent unless re-indexed |

For MoMQGE's exact-task evaluation, prompts and completions are short, so this should not arise. For
code completion it might. **The evaluation harness must record whether any generation hit the context
limit**, since a truncated generation cannot be an exact match and would be scored as a failure for a
reason unrelated to precision.

---

## 6. Decoding strategies

### 6.1 The common pipeline

All strategies operate on the same object — the next-token logit vector `z ∈ R^V` — and differ in how
they turn it into a token. The standard pipeline applies transformations in this order:

```
z (raw logits)
  -> temperature scaling          z / T
  -> repetition / presence penalty  z_i -= penalty for already-generated tokens
  -> top-k truncation             keep the k highest, set the rest to -inf
  -> top-p (nucleus) truncation   keep the smallest set whose probability mass >= p
  -> softmax
  -> sample  (or argmax for greedy)
```

Order matters: temperature before truncation changes which tokens survive.

### 6.2 Greedy

```
next_token = argmax(z)
```

Deterministic, no sampling. Maximizes the probability of each individual step but **not** of the whole
sequence — a locally optimal choice can foreclose a much better continuation.

For MoMQGE, greedy is the right default for **exact-match evaluation**: it removes sampling variance,
so differences between variants A, B, and C reflect the model rather than the RNG. Manuscript §8.2
scores arithmetic by exact match; a stochastic decoder would make that score noisy across runs.

**Recommendation: greedy decoding for all exact-match evaluation.** Record it in the evaluation config.

### 6.3 Temperature

```
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

| `T` | Effect |
|---|---|
| `T → 0` | Approaches greedy (argmax) |
| `T = 1` | The model's own distribution, unmodified |
| `T > 1` | Flattens; increases entropy; more diverse, more errors |
| `T < 1` | Sharpens; decreases entropy; more conservative, more repetitive |

`T = 0` is a convention meaning greedy, not a literal division.

Temperature interacts with MoMQGE in a specific way worth noting: the model's **calibration** may
differ between variants. A ternary-heavy model may be systematically less confident (flatter logits)
than an INT8-heavy one, in which case the same `T` produces different effective diversity. Comparing
variants at fixed `T` is fine; comparing their *optimal* `T` is a different experiment.

### 6.4 Top-k sampling

Keep only the `k` highest-probability tokens, renormalize, sample:

```
S = indices of the k largest logits
p_i = softmax(z_i / T) for i in S, 0 otherwise
```

Prevents sampling from the long tail of near-zero-probability tokens, which is where nonsense comes
from. Fixed `k` regardless of distribution shape — the weakness that top-p addresses.

### 6.5 Top-p (nucleus) sampling

Keep the smallest set of tokens whose cumulative probability reaches `p`:

```
sort tokens by probability descending
take tokens until the cumulative sum >= p   (typically p = 0.9 or 0.95)
renormalize over that set and sample
```

Adapts to distribution shape: when the model is confident, the nucleus is small (maybe one token); when
uncertain, it is large. This is the dominant strategy for open-ended generation.

### 6.6 Min-p

A newer adaptive rule: keep tokens whose probability is at least `p_min × p_max`.

```
threshold = p_min * max(p)
keep tokens with p_i >= threshold
```

Adapts like top-p but relative to the peak rather than the cumulative mass. Behaves well at high
temperature, where top-p's nucleus can become unwieldy.

### 6.7 Repetition and presence penalties

Discourage already-generated tokens:

```
repetition penalty :  z_i <- z_i / penalty       if token i already appeared  (penalty > 1)
presence penalty   :  z_i <- z_i - alpha         if token i already appeared
frequency penalty  :  z_i <- z_i - beta * count(i)
```

Useful for open-ended generation; **harmful for exact tasks**. An arithmetic answer like `6912` may
need to repeat digits that appeared in the operands (`1234 + 5678 = 6912` repeats `1`, `2`, `9`...
well, `6` and `1` and `2`). A repetition penalty would actively suppress the correct answer.

**Recommendation: no repetition or presence penalties for exact-task evaluation.** If used for prose
generation, record the settings and apply them identically across variants.

### 6.8 Strategy recommendation for MoMQGE

| Evaluation | Strategy | Reason |
|---|---|---|
| Multi-digit addition, exact match | **Greedy** | Deterministic; no RNG variance confounding the comparison |
| Code completion, exact match | **Greedy** | Same |
| Code completion, execution pass | Greedy, or `T = 0.2`, top-p 0.9 | Pass-based scoring tolerates surface variation |
| General prose quality (qualitative) | `T = 0.8`, top-p 0.95 | Standard open-ended settings |
| Perplexity / validation loss | **No decoding** — teacher-forced logits | Decoding is not involved in loss computation |

---

## 7. Beam search

### 7.1 The algorithm

Maintain `B_beam` candidate sequences, expanding all of them each step and keeping the best:

```
initialize: beams = [(empty, log P = 0)]

for each step:
    for each beam:
        compute log P(next | beam) for all V tokens
        generate V candidate extensions with cumulative log P
    keep the top B_beam candidates over ALL beams x ALL tokens
    prune beams that ended with <eos> into a completed set

return the completed sequence with the highest length-normalized score
```

Length normalization is essential; without it, longer sequences accumulate more negative log
probability and shorter ones always win:

```
score = (sum of log P) / (length ^ alpha)        alpha typically 0.6-0.7
```

### 7.2 Beam search vs sampling

| Property | Beam search | Sampling |
|---|---|---|
| Objective | Approximate MAP (most likely sequence) | Draw from the model distribution |
| Determinism | Deterministic given `B_beam` | Stochastic |
| Output style | Fluent but generic; prone to repetition | Diverse; occasionally incoherent |
| Cost | `B_beam ×` the decode compute **and** `B_beam ×` the KV cache | 1× |
| Best for | Short, well-defined outputs where one answer is correct | Open-ended generation |

### 7.3 Is beam search right for MoMQGE's exact tasks?

For arithmetic, there is exactly one correct answer. Greedy already finds it if the model is confident.
Beam search with `B_beam = 4` would help only when the model is *nearly* right and the correct token
sequence is the second-best path at some step.

Costs: 4x decode compute and **4x KV cache** (§4.3 — already the dominant memory consumer at batch 32).

**Recommendation: greedy for exact-match evaluation, with beam search as an optional secondary
measurement.** Reporting both is informative: if beam search substantially improves variant C but not
A or B, that says something about the confidence structure of the mixed model. But the *primary*
metric should be greedy, for determinism.

### 7.4 MoE complications in beam search

Each beam routes independently, so a batch of `B_beam` beams produces `B_beam` routing decisions per
layer. Expert batch sizes improve relative to single-beam decode — a small silver lining. But beams
diverge in their cache contents, so cache management must track `B_beam` separate sequences. Standard
implementations handle this by treating beams as a batch dimension with copy-on-branch.

---

## 8. Stopping criteria

### 8.1 The criteria

| Criterion | Mechanism | Notes |
|---|---|---|
| **EOS token** | Stop when `<eos>` is sampled | The primary criterion. Requires the model to have learned to emit it |
| **Max length** | Stop after `N` tokens | Always present as a backstop |
| **Stop strings** | Stop when a literal substring appears in the detokenized text | Needed when the tokenizer splits stop sequences awkwardly |
| **Timeout** | Wall-clock bound | For serving only |

### 8.2 The EOS learning requirement

The model emits `<eos>` only if training taught it to. This requires that **every training example ends
with `<eos>`** and that `<eos>` is included in the loss. Two failure modes:

- `<eos>` masked out of the loss → the model never learns to stop → generation runs to max length
  always, and exact-match scoring sees a correct answer followed by garbage.
- `<eos>` never in the data → same result.

For exact-match evaluation this is critical: if the model generates `6912` followed by 200 more tokens,
is that a match? **The scoring rubric must be fixed before runs** (manuscript §8.2 requires this for
code, and it applies equally here). Options:

| Rubric | Definition | Robustness |
|---|---|---|
| Strict full-sequence match | Entire generated text must equal the target exactly | Brittle; fails on trailing whitespace |
| **Extract-then-match** | Parse the answer out of the generation (e.g. regex for digits after `=`) and compare | **Recommended** — tolerant of formatting, still exact about content |
| Prefix match | The generation must start with the target | Fails if the model emits a preamble |

Extract-then-match is the standard approach for arithmetic evaluation and is the right choice here. The
extraction rule must be specified precisely and applied identically to all variants — an extraction
rule that is more forgiving for one variant's output style than another's is a subtle confound.

### 8.3 Max length for MoMQGE's tasks

```
arithmetic: "1234 + 5678 = 6912"     ~22 tokens with digit splitting (Document 02 §6.5)
            max_new_tokens = 32       generous headroom, prevents runaway cost
code:       short completions
            max_new_tokens = 128      depends on the task definition
```

Setting `max_new_tokens` far above the plausible answer length wastes compute on runaway generations;
setting it below the answer length guarantees failure. Both must be documented.

---

## 9. MoE-specific inference behaviour

### 9.1 Single-token routing is inefficient

At decode, one token produces `k = 2` expert selections per layer. Each selected expert runs a
matrix-vector product on 393,216 parameters (INT8) or the same count of ternary symbols.

```
per expert per layer:
    INT8    : read 393,216 bytes, do 786,432 FLOPs   -> intensity 2 FLOP/byte
    ternary : read  98,304 bytes (packed), do 786,432 FLOPs after unpack -> intensity 8 FLOP/byte
              but the UNPACK costs work
```

Both are far below the ~100 FLOP/byte needed to saturate a modern GPU. **Decode is bandwidth-bound and
the MoE structure makes it worse**, because the same total bytes are spread across more, smaller
operations with more kernel launches.

### 9.2 Expert batching across requests

In a serving setting with `B` concurrent requests, the `B` tokens at a given decode step route to
various experts. With `E = 10` and `k = 2`, each expert sees on average `0.2 B` tokens. At `B = 32`
that is 6.4 tokens per expert — enough for a small GEMM to be more efficient than 6 matrix-vector
products, but not enough for real efficiency.

The **variance** matters more than the mean: with multinomial routing, some experts get 12 tokens and
some get 0 in a given step. Kernels must handle ragged batches. This is precisely the grouped-GEMM
problem of [Document 05 §8.4](05-mixture-of-experts.md#84-strategy-3-grouped--batched-gemm), now
at inference scale where it happens every step.

### 9.3 Mixed precision at inference: the hard systems problem

MoMQGE's experts need **two different kernels**:

| Expert type | Weight format | Natural kernel | Accumulation |
|---|---|---|---|
| INT8 | Packed INT8 + per-channel FP32 scales | INT8 GEMM | **INT32** ([Document 04 §12.2](04-mixed-precision-and-quantization.md#122-why-int8-matmul-needs-int32-accumulation)) |
| Ternary | Packed INT2 + per-tensor FP32 scale | Custom: unpack-and-multiply, or popcount-based | INT16 suffices (`±256` range) |

Ternary matmul can avoid multipliers entirely. Since weights are in `{-1, 0, +1}`:

```
y = sum_i  w_i * x_i  where w_i in {-1, 0, +1}
  = (sum over i where w_i = +1 of x_i)  -  (sum over i where w_i = -1 of x_i)
```

So a ternary matmul is **two masked accumulations**, no multiplication. With bit-packed weights this
becomes a bitmask-and-popcount operation — the approach BitNet-style kernels use. It is potentially
much faster than INT8 GEMM, but it requires a purpose-built kernel that does not exist in standard
libraries.

Consequence for the decode loop: a token routed to one INT8 and one ternary expert requires **two
different kernel invocations with different accumulation dtypes**, then a merge. This is the
heterogeneous-dispatch problem MxMoE addresses. It is real engineering work, and it is the main reason
RQ4 cannot be answered without building it.

### 9.4 Expert residency and offloading

The manuscript's motivating problem (§1) is that inactive experts still occupy memory. At scales where
the expert pool exceeds device memory, options are:

| Strategy | Mechanism | Cost |
|---|---|---|
| Keep all resident | Simple | Memory-bound; the whole point of quantization is to make this feasible |
| **Offload to host RAM** | Fetch an expert when selected | PCIe transfer latency per selection; catastrophic if the routing is unpredictable |
| Prefetch by predicted hotness | Speculatively load likely experts | Needs a hotness predictor; DynaExq's approach (reference [3]) |
| Expert parallelism | Shard experts across devices | All-to-all per layer ([Document 07 §5](07-scaling-and-parallelism.md)) |

MoMQGE's premise is that ternary quantization makes "keep all resident" feasible for larger `E` than
FP16 or INT8 would allow. That is a storage argument, and it is sound. But the *bandwidth* argument of
§1.3 works against it: reading a ternary expert is cheaper than reading an INT8 expert, so the capacity
pool is also the *fast* pool. That is a favourable property worth highlighting — the experts that are
cheap to store are also cheap to read, and the expensive ones are reserved for tokens that need them.

### 9.5 Determinism

Exact-match evaluation requires deterministic generation. Sources of non-determinism to control:

- Sampling RNG → use greedy, or fix the seed.
- Non-deterministic reduction kernels (atomics in scatter-add for MoE aggregation) → disable, or accept
  run-to-run variation.
- Variable expert batch composition in a batched setting → evaluate one sequence at a time for the
  primary metric.

**The MoE scatter-add is a genuine non-determinism source**: accumulating `k` expert outputs into a
token's slot via atomic addition has an unspecified order, and FP16 addition is not associative. For
exact-match scoring this can flip a token. Recommendation: evaluate exact-task instances with batch
size 1 and a deterministic aggregation order.

---

## 10. Batched serving

### 10.1 Static batching

Pad all sequences in a batch to the longest, run together, discard padding. Simple; wastes compute on
padding; the whole batch waits for the longest sequence.

### 10.2 Continuous batching (iteration-level scheduling)

Treat the batch as a **slot pool** rather than a fixed set of sequences:

```
each decode iteration:
    - run one forward step for every active slot
    - any slot that emitted <eos> is retired immediately and its memory freed
    - any waiting request is admitted into a free slot
```

Removes the wait-for-the-longest problem and raises throughput substantially. This is the standard in
modern serving engines.

For MoE, continuous batching has a specific benefit: **more concurrent tokens per step means larger
expert batch sizes** (§9.2), improving dispatch efficiency. MoE models benefit more from continuous
batching than dense models do.

### 10.3 Paged attention

The KV cache for variable-length sequences fragments memory badly. Paged attention allocates the cache
in fixed-size **blocks** (e.g. 16 tokens) with a per-sequence block table, like virtual memory:

```
logical positions 0..P-1  ->  block table  ->  physical block ids
```

Benefits: near-zero fragmentation, memory sharing across sequences (beam search branches share the
common prefix), and dynamic growth without reallocation.

For MoMQGE at `T = 256` the cache is small enough (§4.2: 1 MB per sequence) that paging is unnecessary
at prototype scale. It becomes relevant when context length or batch size grows.

### 10.4 Throughput vs latency

Two conflicting objectives:

| Objective | Favours | Metric |
|---|---|---|
| Low latency (interactive) | Small batch — less queueing, faster per step | TTFT, ITL |
| High throughput (batch processing) | Large batch — amortizes weight reads across tokens | Tokens/second aggregate |

Increasing batch size raises throughput nearly linearly until memory bandwidth or capacity saturates,
while raising per-request latency. The operating point must be stated whenever a number is reported.

For MoMQGE's evaluation, **both should be measured**: single-request latency (the exact-task setting)
and batched throughput (the deployment setting). And both must be measured with real kernels, not fake
quantization (§12).

---

## 11. Speculative decoding

### 11.1 The idea

Decode is bandwidth-bound: one token per full weight read. Speculative decoding uses a **small, fast
draft model** to propose several tokens, then verifies them all in **one** forward pass of the large
model.

```
1. draft model generates gamma candidate tokens autoregressively (cheap)
2. target model runs ONE forward pass over all gamma candidates in parallel (like prefill)
3. accept the longest prefix where the target's distribution matches the draft's
4. resample from the adjusted distribution at the first rejection
5. repeat
```

The acceptance test preserves the target model's exact output distribution — it is not an
approximation. Speedup depends on the draft's acceptance rate; 2–3x is typical.

### 11.2 Relevance to MoMQGE

An interesting structural fit: **the ternary experts could serve as their own draft.**

A token routed to ternary experts is cheap to compute. One could imagine a scheme where the ternary
pool proposes and the INT8 pool verifies — a precision-based rather than size-based speculation. This
is *not* part of the MoMQGE design and would change the semantics (the router would no longer be the
sole arbiter), but it is a natural future direction that the architecture makes thinkable. Worth
mentioning in the paper's future-work section rather than pursuing now.

The conventional version — a separate small draft model — applies to MoMQGE unchanged, with the draft
model being e.g. a dense 2-layer FP16 model. It is an inference optimization orthogonal to the research
questions and should not be included in the primary evaluation.

---

## 12. What fake quantization means for inference measurements

Consolidating [Document 04 §12](04-mixed-precision-and-quantization.md#12-from-fake-quantization-to-real-deployment)
for the inference case specifically.

### 12.1 What the reference implementation can measure

| Quantity | Measurable with fake quantization? | Notes |
|---|---|---|
| Validation loss / perplexity | **Yes** | Quality under quantized forward values |
| Exact-match accuracy | **Yes** | Greedy decoding, deterministic |
| Routing statistics | **Yes** | Independent of kernel implementation |
| Serialized weight bytes (packed) | **Yes, by computation** | Pack the quantized values offline and measure the file; does not require a kernel |
| Theoretical bit budget | **Yes, by computation** | Arithmetic on shapes |
| **Decode latency** | **No** | The forward pass is slower than FP16 |
| **Throughput** | **No** | Same |
| **Peak runtime resident memory** | **No — and it is misleading** | Latent FP32 master weights are resident during QAT; an inference-only load would not have them |

### 12.2 A defensible partial memory measurement

Even without kernels, one can measure the **packed artifact size** honestly:

```
1. Take the trained latent FP32 weights
2. Apply the quantizers offline (the same operators used in training)
3. Serialize the quantized values in their packed form (INT8 bytes, INT2 packed pairs)
4. Serialize the scales
5. Measure the total file size, including alignment and metadata
```

This is a legitimate and meaningful number — it is what a deployment would download and what would be
resident if the runtime loaded only the packed tensors. It is **not** what the fake-quant training
process holds in memory, and the two must never be reported as the same thing.

Report both, labelled:

| Label | Definition |
|---|---|
| `serialized_packed_bytes` | The offline-packed artifact, per §12.2 |
| `qat_resident_bytes` | What the fake-quant training process actually holds (FP32 latent + optimizer + FP16 activations) |
| `inference_resident_bytes` | What a real packed-kernel runtime would hold — **not measurable without building it** |

The third is what RQ4 asks about and what H3 says cannot be answered by fake quantization alone.

### 12.3 The honest summary for the paper

A sentence that should appear near any systems discussion:

> All quality results in this work are obtained under fake quantization with FP32 latent master
> weights. No latency, throughput, or runtime-memory result is claimed. The packed-serialization
> figures reported are computed from the trained quantizers offline and represent the artifact a
> deployment would load, not the memory footprint of the reference implementation, which is larger
> than an equivalent FP16 model.

---

## 13. Failure modes

| Failure | Symptom | Cause | Fix |
|---|---|---|---|
| Model never emits `<eos>` | Every generation runs to max length | `<eos>` masked out of the loss, or absent from data | Include `<eos>` in the target and the loss ([Document 03 §3.3](03-training-pipeline.md)) |
| Prefill/decode mismatch | Logits differ between the two modes for the same prefix | Cache indexing, mask, or position bug | Equivalence test (§5.2) |
| RoPE applied to cached K | Quality degrades with generation length | Double rotation | Rotate only the fresh `k_t`; never the cache (§5.3) |
| Position index restarts at 0 on decode | Degraded generation | Deriving position from cache length incorrectly | Track absolute position explicitly |
| Context overflow | Crash or wrapped positions | Generation exceeds trained `T = 256` | Hard stop; record occurrences (§5.4) |
| Repetition penalty breaks arithmetic | Correct digits suppressed | Penalty applied to digits present in the prompt | No penalties for exact tasks (§6.7) |
| Non-deterministic exact-match scores | Score varies across identical runs | Atomic scatter-add ordering in MoE aggregation | Batch size 1, deterministic aggregation (§9.5) |
| Beam search OOM | Memory exhaustion | `B_beam ×` the KV cache, which already dominates (§4.4) | Greedy for the primary metric (§7.3) |
| Latency reported from fake quantization | "Slower than FP16" presented as a finding | Category error | §12; H3 |
| Expert bytes reported without the head | Latency analysis misses the dominant term | Only expert memory reported | Full per-step byte table (§4.5) |
| Ragged expert batches crash the kernel | Failure at decode with batch > 1 | Grouped GEMM assumes fixed shapes | Capacity factor or a ragged-batch kernel (§9.2) |

---

## 14. v2: Inference after hardening (proposed)

**Status: PROPOSED.** Not implemented. §1–§13 describe v1 inference, which remains the reference and
applies unchanged to the **Baseline**. Source: [`010-update_arch.md`](010-update_arch.md).

### 14.1 Only a hardened checkpoint has an inference story

This is the first thing to establish, because it inverts the usual order of work.

| Checkpoint | Weight representation | Deployable? |
|---|---|---|
| Stage 1–3 (soft) | `W_eff,e = sum_b P(b|e) Q_b(W_e)` — a dense FP tensor whose values are in **no** level set | **No.** It cannot be packed, and no kernel can execute it |
| Stage 4 (hard) | `W_eff,e = Q_{b*(e)}(W_e)` — one real quantizer per expert | **Yes**, subject to the kernel requirements in §14.5 |

A soft-phase checkpoint is a research artifact. Its forward pass computes four quantized branches per
expert and blends them, so it is ~4x the quantization work of a hardened model *and* has no packed
representation at all. **No inference number — not bytes, not latency, not throughput — may be
derived from a soft-phase checkpoint**, for the same reason §12 forbids deriving them from fake
quantization: the artifact being measured is not the artifact that would be deployed.

Everything below therefore assumes a Stage-4 checkpoint.

### 14.2 Per-expert byte cost at each learned precision

At `393,216` weights per expert ([Document 01 §10.1](01-architecture-overview.md)), values plus scale
metadata:

| `b*(e)` | Packed values | Scales (FP32) | Bytes per expert |
|---|---|---|---|
| `ternary` | `393,216 * 2 / 8 = 98,304 B` | 3 (per tensor) = `12 B` | `98,316 B` |
| `int2` | `393,216 * 2 / 8 = 98,304 B` | 1,280 (per channel) = `5,120 B` | `103,424 B` |
| `int4` | `393,216 * 4 / 8 = 196,608 B` | 1,280 = `5,120 B` | `201,728 B` |
| `int8` | `393,216 * 8 / 8 = 393,216 B` | 1,280 = `5,120 B` | `398,336 B` |

Two observations:

1. **`ternary` and `int2` have identical value bytes** (`98,304 B`) and differ only in scale
   metadata (`12 B` vs `5,120 B` — a 5.21% overhead for `int2`). This is the storage-identity problem
   of [Document 04 §14.7](04-mixed-precision-and-quantization.md) seen from the inference side: a
   byte total alone cannot tell you which one the learner chose, and the two require **different
   kernels** (§14.5).
2. **The per-expert spread is 4.05x** (`398,336 / 98,316`), essentially the same as v1's 4x spread in
   §1.3. What changes in v2 is not the range but *who decides which end of it each expert sits at* —
   a learned outcome rather than a fixed index rule.

### 14.3 Per-step weight reads

Extending §4.5. Eight expert slots are read per decode step (`k = 2` experts x 4 layers):

| Pool allocation | Expert bytes per decode step |
|---|---|
| all `ternary` | `8 * 98,316 = 786,528 B = 0.787 MB` |
| all `int2` | `8 * 103,424 = 827,392 B = 0.827 MB` |
| all `int4` | `8 * 201,728 = 1,613,824 B = 1.614 MB` |
| all `int8` | `8 * 398,336 = 3,186,688 B = 3.187 MB` |

Expert-driven spread: `3,186,688 - 786,528 = 2,400,160 B = 2.400 MB`.

The shared terms, with the v2 router substituted into §4.5's table:

```
always read (shared):
    embedding row           :   256 bytes                    (unchanged)
    attention weights       :   4 * 256 * 256 * 1 = 262,144  x 4 layers = 1.05 MB   (unchanged)
    router weights          :   99,978 * 2 = 199,956 bytes   x 4 layers = 0.800 MB  << v2
                                                                              (v1 was 20 KB)
    norm gains              :   negligible
    LM head                 :   16,000 * 256 * 2 = 8.19 MB   <-- still DOMINATES
```

**The router change is a constant added to every decode step:**

```
v1 router : 10,240  params * 2 B =  20,480 B = 0.020 MB
v2 router : 399,912 params * 2 B = 799,824 B = 0.800 MB
delta                        = 779,344 B = 0.779 MB
```

Against §4.5's documented ~10.0 MB cheapest per-step total, that is **7.8%**, paid unconditionally —
the router is dense and always active, unlike the 2-of-10 experts.

| Routing case | v1 total | v2 total |
|---|---|---|
| Cheapest (all `ternary`) | ~10.0 MB | ~10.8 MB |
| Most expensive (all `int8`) | ~12.4 MB | ~13.2 MB |

**§4.5's headline finding survives, slightly weakened.** The FP16 LM head is 8.19 MB of ~10.8 MB —
about **76%** of v2's per-step traffic, down from ~82% in v1. The expert-driven variation moves total
traffic by about **±11%**, down from ±12%. So:

> At the starter scale, a 39x larger router makes the expert-precision allocation *marginally less*
> relevant to decode latency, not more. The head still dominates.

This is worth stating plainly, because the intuitive expectation is the opposite: v2 adds a real
always-on cost, so one might expect the precision story to matter more. It does not, because the cost
lands on a term that was already negligible and the dominant term is untouched.

### 14.4 §9.4's favourable property is now a learned outcome, not a guarantee

§9.4 observes that in v1 "the experts that are cheap to store are also cheap to read," which it calls
a favourable property worth highlighting. In v1 this is **guaranteed by construction**: experts 0–1
are INT8 and 2–9 are ternary, permanently.

In v2 it is **not guaranteed**. `b*(e)` is learned, so the pool can end up with high-precision experts
carrying most of the traffic — the expensive-to-read pool becoming the hot pool. The traffic-weighted
mean precision ([Document 08 §16.5](08-evaluation.md)) is the quantity that decides this, and it is
not the same as the unweighted pool average:

```
unweighted pool mean      = sum_e c(b*(e)) / E
traffic-weighted mean     = sum_e frac_e * c(b*(e))
```

A pool with one `int8` expert at 80% traffic and nine `ternary` experts at 20% has an unweighted mean
of `2.6` bits and a traffic-weighted mean of `6.8` bits — a 2.6x understatement if only the
unweighted figure is reported. **§9.4's favourable property becomes an empirical claim to be checked,
not a design property to be asserted.**

### 14.5 Kernels and accumulation, per width

§9.3's two-kernel table extends to four rows:

| `b*(e)` | Weight format | Natural kernel | Accumulation |
|---|---|---|---|
| `ternary` | Packed INT2 + per-tensor FP32 scale | Unpack-and-multiply or popcount (§9.3) | INT16 suffices under §9.3's stated range |
| `int2` | Packed INT2 + per-channel FP32 scales | 4-level narrow GEMM | **INT32** — see below |
| `int4` | Packed INT4 + per-channel FP32 scales | 4-bit GEMM | **INT32** |
| `int8` | Packed INT8 + per-channel FP32 scales | INT8 GEMM | **INT32** ([Document 04 §12.2](04-mixed-precision-and-quantization.md#122-why-int8-matmul-needs-int32-accumulation)) |

**`ternary` and `int2` MUST NOT share a kernel.** They share a 2-bit container width, which makes
sharing look attractive, but they have different symbol sets (`{-1,0,+1}` vs `{-2,-1,0,+1}`) and
different scale conventions (abs-mean per tensor vs abs-max-derived per channel). A single kernel
handling both would branch per element — exactly the branching that makes packed kernels slow. The
correct count is **four kernels**, not three.

Accumulation worst case over `d = 256` terms, weights at their largest reachable magnitude and
activations in `[-128, 127]`:

```
ternary : 256 * 1   * 128 =      32,768    fits FP16 (65,504) and is near INT16's limit
int2    : 256 * 2   * 128 =      65,536    FP16 max = 65,504  -> OVERFLOWS by 32
int4    : 256 * 8   * 128 =     262,144                        -> OVERFLOWS by 4.0x
int8    : 256 * 127 * 128 =   4,161,536                        -> OVERFLOWS by 63.5x
```

The `int2` row is the dangerous one. It exceeds FP16's maximum by **32**, which is `0.05%`. An
FP16-accumulating 2-bit kernel therefore overflows only when both the weight and the activation range
saturate simultaneously — an intermittent, magnitude-dependent wrong answer that passes casual testing
and fails in production. It MUST have a dedicated saturation test, not a "typical input" test.

### 14.6 Measurement gates

§12.1's table, extended for v2:

| Quantity | Measurable? | Notes |
|---|---|---|
| Validation loss / perplexity (hardened) | **Yes** | §12.1, unchanged |
| Exact-match accuracy (hardened) | **Yes** | §12.1, unchanged |
| Routing statistics | **Yes** | §12.1, unchanged |
| Precision distribution, precision entropy | **Yes** | [Document 08 §16.2–16.3](08-evaluation.md) |
| Serialized packed bytes | **Yes, by computation** | §12.2 — now **allocation-dependent**, so state which `b*(e)` it reflects |
| Theoretical bit budget | **Yes, by computation** | Both cost vectors ([Document 04 §14.7](04-mixed-precision-and-quantization.md)) |
| Anything from a **soft-phase** checkpoint | **No** | §14.1 — not a deployable representation |
| **Decode latency** | **No** | §12.1, unchanged |
| **Throughput** | **No** | §12.1, unchanged |
| **Peak runtime resident memory** | **No — and misleading** | §12.1, unchanged |

### 14.7 What may not be claimed

Extends §12.3. A v2 results document MUST NOT:

1. Report latency, throughput, or runtime memory from the fake-quant implementation (unchanged, §12.1).
2. Report **any** inference quantity from a soft-phase checkpoint (§14.1).
3. Report a single "model size" for a v2 run without stating the learned allocation it reflects — size
   is an outcome, not a constant (§14.2).
4. Report a byte total as evidence of the learned precision allocation, since `ternary` and `int2` are
   storage-identical (§14.2).
5. Claim §9.4's "cheap to store is cheap to read" property for v2 without measuring the
   traffic-weighted mean precision (§14.4).
6. Claim that v2 reduces per-step traffic relative to v1. It does not: the router adds a constant
   `0.779 MB` to every step (§14.3). The v2 claim is about **precision allocation under a budget**, not
   about absolute traffic.

---

## 15. Checklist

Items marked **[v2]** apply to the proposed MoMQGE-LP variant only. The v1 Baseline MUST satisfy the
unmarked items and MUST NOT be modified to satisfy the **[v2]** ones.

**Cache and loop**

- [ ] KV cache implemented for all 4 layers; `K` and `V` only, never `Q`.
- [ ] Cache dtype FP16, consistent with the spec's attention-score precision; KV quantization deferred
      to an ablation.
- [ ] Prefill and decode modes produce numerically identical logits for a shared prefix (equivalence
      test).
- [ ] Absolute position tracked correctly across prefill and decode; RoPE applied once, to fresh `k` only.
- [ ] Context-limit behaviour defined (hard stop) and occurrences recorded during evaluation.
- [ ] KV-cache bytes reported separately from weight bytes in any memory figure.

**Decoding**

- [ ] **Greedy** decoding for all exact-match evaluation; recorded in the evaluation config.
- [ ] No repetition, presence, or frequency penalties for exact-task evaluation.
- [ ] Sampling settings (if any) identical across variants A, B, and C.
- [ ] `max_new_tokens` set per task, documented, and generous enough not to truncate correct answers.
- [ ] Beam search, if used, is a secondary measurement with length normalization specified.

**Stopping and scoring**

- [ ] `<eos>` present in training data and included in the loss.
- [ ] The answer-extraction rule for exact match specified **before** runs and applied identically to
      all variants.
- [ ] Generations that hit the context limit or max length are flagged, not silently scored as failures.

**MoE inference**

- [ ] Decode-step expert batch size understood and reported (at `B = 1` it is 1).
- [ ] Ragged expert batches handled or explicitly out of scope for the reference implementation.
- [ ] Aggregation order deterministic for exact-match evaluation.
- [ ] The two-kernel requirement (INT8 + ternary) identified as the production blocker for RQ4.
- [ ] Per-step weight-read bytes tabulated by routing case (§4.5), including the LM head.

**Measurement discipline**

- [ ] TTFT, ITL, throughput, and end-to-end latency defined and reported separately.
- [ ] Batch size and operating point stated with every latency number.
- [ ] No latency or throughput claimed from the fake-quant reference implementation.
- [ ] `serialized_packed_bytes`, `qat_resident_bytes`, and `inference_resident_bytes` distinguished by
      name in every report.
- [ ] The §12.3 disclosure sentence included wherever systems results are discussed.

**v2 inference after hardening [v2]**

- [ ] **[v2]** Every inference quantity derived from a **Stage-4 hardened** checkpoint. No number from
      a soft-phase checkpoint.
- [ ] **[v2]** Each expert operates at exactly one learned precision `b*(e)`; verified against the
      checkpoint's stored hard selection.
- [ ] **[v2]** Per-expert byte cost reported for the **actual** allocation, not a hypothetical one.
- [ ] **[v2]** The learned allocation reported **by name**, because `ternary` and `int2` are
      storage-identical in bytes.
- [ ] **[v2]** Router row in the per-step byte table updated: `0.800 MB`, not v1's `20 KB`.
- [ ] **[v2]** It is stated that the router adds a constant `0.779 MB` to every decode step, and that
      v2 does **not** reduce per-step traffic relative to v1.
- [ ] **[v2]** The LM head's share of per-step traffic recomputed for v2 (~76%, down from ~82%).
- [ ] **[v2]** Traffic-weighted mean precision reported alongside the unweighted pool mean; §9.4's
      "cheap to store is cheap to read" property checked rather than assumed.
- [ ] **[v2]** Four kernels identified as the production requirement, not three. `ternary` and `int2`
      do **not** share a kernel despite sharing a 2-bit container width.
- [ ] **[v2]** INT32 accumulation for `int2`, `int4`, and `int8`; a dedicated saturation test for the
      `int2` case (`256 * 2 * 128 = 65,536 > 65,504`).
- [ ] **[v2]** Serialized packed bytes labelled with the allocation they reflect, since size is a
      learned outcome in v2 rather than an architectural constant.
- [ ] **[v2]** No claim that v2 reduces absolute per-step traffic. The v2 claim is precision allocation
      under a budget.
