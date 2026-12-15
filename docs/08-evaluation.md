# 08 — Evaluation

How to measure whether MoMQGE's hypotheses hold. Every metric in manuscript §8.2, expanded into an
operational protocol: what is computed, on what data, with what settings, and how the result is
reported. Ends with the pre-registered success criterion and the threats to validity.

**Prerequisites:** [Document 03](03-training-pipeline.md), [Document 05 §9](05-mixture-of-experts.md#9-routing-telemetry).
**Related:** [04 §9](04-mixed-precision-and-quantization.md#9-bit-accounting-the-discipline) for
memory accounting; [06 §12](06-inference-and-decoding.md#12-what-fake-quantization-means-for-inference-measurements)
for what may and may not be measured.

---

## Table of contents

1. [What is being tested](#1-what-is-being-tested)
2. [General language quality: loss and perplexity](#2-general-language-quality-loss-and-perplexity)
3. [Exact arithmetic evaluation](#3-exact-arithmetic-evaluation)
4. [Code evaluation](#4-code-evaluation)
5. [Routing evaluation — testing H2](#5-routing-evaluation--testing-h2)
6. [Statistical protocol: seeds, variability, and significance](#6-statistical-protocol-seeds-variability-and-significance)
7. [Memory accounting protocol](#7-memory-accounting-protocol)
8. [Latency and throughput protocol](#8-latency-and-throughput-protocol)
9. [The pre-registered success criterion](#9-the-pre-registered-success-criterion)
10. [Ablation evaluation](#10-ablation-evaluation)
11. [Standard benchmark suites and their relevance](#11-standard-benchmark-suites-and-their-relevance)
12. [Human evaluation](#12-human-evaluation)
13. [Safety and behavioural evaluation](#13-safety-and-behavioural-evaluation)
14. [Threats to validity](#14-threats-to-validity)
15. [The results-report template](#15-the-results-report-template)
16. [v2: Learnable-precision evaluation (proposed)](#16-v2-learnable-precision-evaluation-proposed)
17. [Checklist](#17-checklist)

---

## 1. What is being tested

### 1.1 The four research questions, operationalized

From manuscript §1.1, each mapped to the measurement that would answer it:

| RQ | Question | Measurement | Section |
|---|---|---|---|
| **RQ1** | At matched expert-memory and top-k compute, does mixed INT8/ternary improve exact-task accuracy over all-ternary and all-4-bit? | Exact-match accuracy on held-out arithmetic and code, C vs A vs B, ≥3 seeds | §3, §4, §6 |
| **RQ2** | Can a global router learn to allocate exact/syntax-sensitive patterns to the precise group without task labels? | Conditional precise-group assignment share, exact-task tokens vs prose tokens | §5 |
| **RQ3** | How does the INT8 capacity fraction affect the loss/exactness/memory trade-off? | The precise-memory-share ablation: 10%, 25%, 50% | §10 |
| **RQ4** | Do theoretical ternary savings translate into deployed memory and latency once packing and dispatch are included? | Serialized packed bytes; latency **only** with real kernels | §7, §8 |

### 1.2 The three hypotheses

| H | Claim | Falsified when |
|---|---|---|
| **H1** | The mixed variant achieves higher exact-match accuracy than both equal-memory baselines while keeping general validation loss within the variability of the strongest baseline | C does not beat both A and B on exact tasks; **or** C's general loss falls outside the best baseline's seed-level spread |
| **H2** | Routing statistics show non-uniform use of the precise group on exact or code-oriented inputs | The conditional precise-group share is statistically indistinguishable between exact-task and prose inputs |
| **H3** | Fake-quantization experiments establish quality trends but do not demonstrate inference speedups | Not falsifiable — it is a methodological commitment. Violating it means reporting a speed claim from fake quantization |

### 1.3 The critical separation of H1 and H2

Manuscript §8.3 makes a point that is easy to lose and that this document is built around:

> If the router does not use the precise group differently from the ternary group, the specialization
> hypothesis is not supported **even if the mixed model happens to score better**.

So there are four possible outcomes, not two:

| | H2 supported (specialization) | H2 not supported (no specialization) |
|---|---|---|
| **H1 supported** | The design works as intended. Strongest result | The mixed model wins, but *not through learned routing* — it wins because INT8 experts are simply better. Weaker, different claim |
| **H1 not supported** | The router specializes but specialization does not help exact tasks. Informative negative | Nothing happens. Cleanest falsification of the premise |

**All four must be reportable.** An evaluation protocol that cannot distinguish them cannot answer the
research questions. Section 5 exists to make the distinction possible.

---

## 2. General language quality: loss and perplexity

### 2.1 Validation loss

The primary general-quality metric. Computed exactly as the training loss but on held-out data, with no
gradient, no dropout (MoMQGE has none), and identical packing.

```
L_val = mean over all validation tokens of  CE(logits_t, target_t)
```

Requirements:

- **Teacher-forced.** No generation. The model sees the true prefix and predicts the next token.
- **FP32 accumulation** over the `V`-way cross-entropy
  ([Document 04 §5.2](04-mixed-precision-and-quantization.md#52-momqges-explicit-precision-map)).
- **The MoE balance loss is NOT included.** `L_val` must be pure cross-entropy, or it is not comparable
  across variants with different `E`
  ([Document 03 §5.4](03-training-pipeline.md#54-the-total-momqge-objective)).
- **Masked positions excluded** from the mean, and the denominator is the true unmasked token count.
- **The entire validation set**, not a subset. At prototype scale the full pass is cheap, and
  subsampling adds variance for no benefit.

### 2.2 Perplexity

```
PPL = exp(L_val)
```

Perplexity is a monotone transform of loss, so it carries no additional information. It is reported
because it is interpretable: `PPL = 20` means the model is, on average, as uncertain as a uniform
choice over 20 tokens.

Two traps:

1. **Perplexity is not comparable across tokenizers.** A tokenizer that produces fewer tokens per
   sentence will show lower perplexity on the same text, because each token carries more information.
   Since MoMQGE holds the tokenizer fixed across variants (§10.3 of Document 03), internal comparisons
   are valid — but comparing MoMQGE's perplexity to a published number from a different tokenizer is
   meaningless. **Never do it.**

   The normalization that makes cross-tokenizer comparison possible is **bits per byte**:

   ```
   BPB = (L_val * n_tokens) / (n_bytes * ln 2)
   ```

   Report BPB alongside perplexity. It costs nothing and makes the number interpretable outside the
   project.

2. **Perplexity differences are small numbers.** A 0.02 difference in `L_val` is a ~2% difference in
   PPL at `PPL ≈ 20`. Whether that is meaningful depends entirely on the seed spread (§6). Reporting
   PPL to four significant figures without an error bar is false precision.

### 2.3 What "within the variability of the strongest baseline" means

The success criterion (§9) is stated in terms of seed-level variability, so that variability must be
measured and reported:

```
for each variant:
   run 3 seeds
   L_val^(1), L_val^(2), L_val^(3)
   report:  mean, standard deviation, and the individual values
```

With `n = 3`, the standard deviation estimate itself is noisy — the sample standard deviation with 2
degrees of freedom has a relative standard error of ~50%. **This is a real limitation of a 3-seed
protocol** and should be stated. Options:

| Option | Cost | Benefit |
|---|---|---|
| `n = 3` (spec minimum) | Baseline | Detects large effects only |
| `n = 5` | 1.67x | Substantially better spread estimate |
| `n = 10` | 3.3x | Enough for a credible t-test |
| Report the **range** rather than the SD | Free | More honest at `n = 3`; less statistical |

Recommendation: **`n = 5` for the primary comparison if budget allows**, and report individual seed
values always, not just aggregates. At `n = 3`, showing all three numbers lets a reader judge the
spread directly rather than trusting a noisy SD.

### 2.4 Validation curve, not just final loss

Report `L_val` as a function of training step for every seed, not only the final value. Reasons:

- A variant may converge faster but plateau lower, or vice versa. The final number hides this.
- QAT runs can show instability that recovers; a final-value-only report misses it.
- Overfitting is visible as a validation curve turning upward. At prototype scale with multiple epochs
  over a small corpus, this is a real possibility
  ([Document 03 §12.1](03-training-pipeline.md#121-token-budget)).
- The **best** validation loss across steps and the **final** validation loss can differ materially.
  Report both, and state which one the success criterion uses. Using "best across steps" invites
  selection bias; using "final" is cleaner but can penalize a variant with a slightly different
  convergence rate. **Pre-register the choice.**

---

## 3. Exact arithmetic evaluation

This is the primary metric for H1 and the one most easily invalidated by a methodological slip.

### 3.1 Task definition

From manuscript §7.2: multi-digit addition, evaluated by exact match (§8.2).

A precise task specification must fix:

| Parameter | Example value | Why it matters |
|---|---|---|
| Operation | Addition only (baseline) | Subtraction/multiplication are different difficulty classes |
| Operand digit range | 2–6 digits | Determines difficulty; must span the trained range and possibly exceed it |
| Number of operands | 2 (baseline); 3 (generalization probe) | More operands test composition |
| Carry rate | Controlled: 0%, ~50%, 100% | Carry-free addition is far easier; the mix determines what is being measured |
| Leading zeros | Forbidden | Otherwise the answer is not canonical |
| Template | `"<a> + <b> = <c>"` | Fixed surface form |
| Prompt form | `"1234 + 5678 = "` with the model completing | Completion, not question-answering |
| Generation settings | Greedy, `max_new_tokens = 32`, no penalties | Determinism ([Document 06 §6.8](06-inference-and-decoding.md#68-strategy-recommendation-for-momqge)) |
| Scoring | Extract digits after `=`, compare exactly | Rubric fixed **before** runs |

### 3.2 Difficulty stratification

Reporting one aggregate exact-match number is insufficient, because the aggregate can hide the actual
effect. Stratify by:

```
digit count     : 2, 3, 4, 5, 6
carry count     : 0, 1, 2, 3+
operand magnitude: within training range / held-out range
```

A plausible outcome is that all variants solve 2-digit addition at 100% and 6-digit at 0%, with any
real difference concentrated in the middle. **The stratified table is the result; the aggregate is the
summary.**

### 3.3 The generalization split

Manuscript §7.2 requires held-out instances; §11 warns that "synthetic addition and simple code can
overstate exact-task capability if the test set is too similar to training examples."

Three levels of held-out-ness, in increasing strength:

| Level | Construction | What it tests |
|---|---|---|
| **L1: random instances** | Same generator, different random draws | Memorization vs interpolation. Weakest |
| **L2: held-out operand ranges** | Train on operands in `[1000, 5000)`; test on `[5000, 9999)` | Extrapolation to unseen magnitudes |
| **L3: held-out templates / compositions** | Train on 2-operand; test on 3-operand. Train on `a + b =`; test on `sum(a,b) =` | Compositional generalization |

**Report all three separately.** An L1-only result is close to meaningless for the hypothesis; L2 and
L3 are where a precision advantage would actually show up, if it exists.

There is a specific reason L2 matters for MoMQGE: multi-digit addition with carries is a **procedural**
task whose difficulty is roughly uniform across operand magnitude. If a model memorizes the training
range and fails outside it, that is a capacity failure, not a precision failure. If it generalizes
across magnitude but fails when carries increase, that is a computation failure — which is what INT8
precision might plausibly help with. **The two failure modes have different implications for H1, and
only a stratified split distinguishes them.**

### 3.4 Leakage controls

| Control | Verification |
|---|---|
| No test instance appears in training data | Hash every `(a, b)` operand pair; assert disjoint sets |
| No test instance appears in the tokenizer training corpus | Same hash check against the tokenizer corpus ([Document 02 §6.4](02-tokenization-and-embeddings.md#64-vocabulary-coverage-of-the-exact-task-mixture)) |
| Digits tokenize to single tokens in both train and test | Run the tokenizer tests T2/T3 on test instances |
| Test instances fit in the context window | Assert max token length < 256 |
| The generator's RNG seed for the test set is recorded and distinct | Run manifest |

### 3.5 Exact-match scoring implementation

```
1. generate with greedy decoding, max_new_tokens = 32
2. detokenize the generated ids
3. apply the extraction rule:  match /=?\s*(-?\d+)\s*$/  and take the last digit run
   (the rule must be written down verbatim in the eval config)
4. normalize: strip leading zeros, strip whitespace
5. compare to the ground-truth string
6. record: pass/fail, the raw generation, the extracted answer, the ground truth
```

Step 6 is essential. **Keep the raw generations.** When a variant scores unexpectedly, the raw
generations are the only way to distinguish "the model computed the wrong answer" from "the model
computed the right answer in an unexpected format" from "the model did not stop generating."

A frequent finding at small scale: the model emits the correct digits followed by additional text, and
the extraction rule fails. This is a **scoring bug, not a model failure**, and it can differ between
variants if their stopping behaviour differs. Inspecting raw generations catches it.

### 3.6 Sample size and power

Exact-match accuracy is a binomial proportion. Its standard error is `sqrt(p(1-p)/n)`:

| `n` test instances | SE at `p = 0.5` | 95% CI half-width |
|---|---|---|
| 100 | 5.0% | ±9.8% |
| 500 | 2.2% | ±4.4% |
| 1,000 | 1.6% | ±3.1% |
| 5,000 | 0.7% | ±1.4% |
| 10,000 | 0.5% | ±1.0% |

With `n = 100`, a difference of less than ~14 points between variants is not distinguishable from
noise. **Use at least 1,000 test instances per stratum**, and more for the aggregate. Exact-task
instances are free to generate — there is no reason to be stingy. This is the cheapest way to
substantially increase the experiment's power.

Note that the CI above is per-run. Across 3 seeds the variability compounds, so the effective CI on a
variant's mean accuracy is wider.

---

## 4. Code evaluation

Manuscript §8.2 lists "Exact-match or pass-based score on short code completion," with the note that
the "evaluation rubric must be fixed before runs."

### 4.1 The rubric choice

| Rubric | Mechanism | Pros | Cons |
|---|---|---|---|
| **Exact string match** | Generated text must equal the reference | Simple, deterministic, no sandbox | Brittle: whitespace, variable names, and equivalent formulations all fail |
| **Normalized string match** | Canonicalize whitespace/case, then compare | Less brittle | Still fails on functionally-equivalent alternatives |
| **Execution pass (pass@1)** | Run the code against test cases | Measures what actually matters | Needs a sandbox; nondeterminism from execution; a whole security surface |
| **AST match** | Parse and compare syntax trees | Immune to formatting | Needs a parser per language; fails on semantically-equivalent different ASTs |

For "simple code examples" at prototype scale, **normalized string match** is the pragmatic choice: it
avoids the sandbox entirely while being less brittle than exact match. If execution-based scoring is
used, the sandbox requirements are substantial and must be planned.

### 4.2 What "simple code" should mean

The task must be within a 4-layer, `d = 256` model's capability, or the metric is floor-limited for all
variants and uninformative. Candidates:

| Task | Feasibility at prototype scale |
|---|---|
| Complete a one-line function body (`def add(a,b): return ___`) | Plausible |
| Complete a variable assignment from context | Plausible |
| Emit syntactically balanced brackets | Plausible |
| Write a loop with correct bounds | Marginal |
| Implement an algorithm | **Not plausible** |

**Recommendation:** a synthetic generator producing short, templated Python-like completions, with the
difficulty calibrated by a pilot run so that the baseline variants land in the 20–80% range. A metric
where every variant scores 0% or every variant scores 100% measures nothing.

### 4.3 Syntax-sensitive metrics beyond exact match

Since the stated purpose is testing "syntax-sensitive generation," auxiliary metrics are informative
even if not primary:

| Metric | Definition | What it reveals |
|---|---|---|
| Parse rate | Fraction of generations that parse without error | Basic syntactic competence |
| Bracket balance rate | Fraction with balanced `()[]{}` | A narrow but sensitive syntactic property |
| Keyword validity | Fraction of emitted identifiers that are declared | Hallucination of undefined names |
| Edit distance to reference | Normalized Levenshtein | A graded score where exact match is binary |

Edit distance is particularly useful here: it gives a **continuous** measure where exact match gives a
binary one, which increases statistical power at small sample sizes. Report it alongside exact match,
clearly labelled as secondary.

### 4.4 Code and tokenization

Per [Document 02 §6.3](02-tokenization-and-embeddings.md#63-code-tokenization), code evaluation is
tokenizer-sensitive in ways arithmetic is not:

- Indentation must survive the tokenizer round trip, or the model cannot express it.
- Exact string match penalizes tokenization artifacts (e.g. a space absorbed into a merge).
- If the corpus is prose-only, code tokens are rare and their embeddings are undertrained — a confound
  that affects all variants equally but depresses absolute scores.

Include a sample of the code generator's output in the tokenizer training corpus
(but not the eval instances) per §6.4 of Document 02.

---

## 5. Routing evaluation — testing H2

This is the measurement that distinguishes "the design works as intended" from "the design works for an
unintended reason" (§1.3). It is the most MoMQGE-specific section of the evaluation and the one most
likely to be under-implemented.

### 5.1 The null hypothesis and the null value

Under uniform routing with `E = 10` and `k = 2`, the precise group receives:

```
share_precise_null = 2 / 10 = 20%
```

This is the value the load-balancing loss actively pushes toward
([Document 05 §6.4](05-mixture-of-experts.md#64-behaviour-at-the-extremes)). **Any deviation from 20%
is evidence against uniform allocation** — but a global deviation is not what H2 predicts.

### 5.2 The conditional measurement

H2 predicts **input-dependent** deviation:

```
share_precise(exact-task tokens)  >  share_precise(prose tokens)
```

Define the specialization index:

```
S = share_precise(exact tokens) - share_precise(prose tokens)
```

| `S` | Interpretation |
|---|---|
| `S ≈ 0` | No specialization. H2 not supported |
| `S > 0` | Precise group favored on exact tasks. **Supports H2** |
| `S < 0` | Precise group favored on prose — the opposite of the hypothesis. Informative and unexpected |

Report `S` per layer, per seed, with mean and spread.

### 5.3 Token-level vs sequence-level attribution

A subtlety that must be decided and documented. "Exact-task tokens" could mean:

| Definition | Granularity | Comment |
|---|---|---|
| **Sequence-level** | All tokens in a sequence from the exact-task corpus count as exact | Simplest; robust; includes the template text (`=`, spaces) which is not itself "hard" |
| **Token-level by class** | Only digit and operator tokens count as exact | Finer; directly tests the hypothesis about numeric computation |
| **Position-level** | Only tokens in the *answer* span count | Tests where the computation actually happens |

The hypothesis in the manuscript is about "exact or syntax-sensitive **token patterns**," which suggests
token-level. But token-level requires per-token provenance labels through the whole pipeline
([Document 05 §9.2](05-mixture-of-experts.md#92-group-statistics--the-h2-signals)).

**Recommendation: compute both.** Sequence-level as the primary (simple, robust, hard to get wrong) and
digit-token-level as the secondary (closer to the hypothesis). If they disagree, that disagreement is
itself a finding — it would mean the router distinguishes *contexts* rather than *token types*, which
is a more interesting result than the one predicted.

### 5.4 Router entropy by input class

A second, independent signal:

```
H(exact tokens) = mean over exact-task tokens of  -sum_e p_e log p_e
H(prose tokens) = mean over prose tokens of the same
```

| Pattern | Interpretation |
|---|---|
| `H(exact) < H(prose)` | The router is **more confident** on exact tasks — consistent with learned specialization |
| `H(exact) ≈ H(prose)` | No input-dependent routing structure |
| `H(exact) > H(prose)` | The router is *less* sure on exact tasks — possibly the hard tokens are genuinely ambiguous |

Entropy is a cleaner signal than share in one respect: it does not depend on which experts are chosen,
only on how peaked the distribution is. A router could specialize in *confidence* without specializing
in *group*, and only entropy would show it.

### 5.5 Co-selection analysis

From [Document 05 §9.3](05-mixture-of-experts.md#93-router-health): the `10 x 10` histogram of expert
pairs, split by input class.

Patterns to look for:

| Pattern | Interpretation |
|---|---|
| `(0,1)` — both precise — over-represented on exact tokens | The router treats the precise group as a unit for hard inputs. Strong H2 support |
| `(0,e)` with `e` ternary, over-represented on exact tokens | A precise+ternary pairing — a division of labour. Also H2 support, and more interesting |
| No difference between classes | H2 not supported |
| Precise experts never co-selected with each other | The router diversifies; may indicate the balance loss is suppressing precise-pair selection |

### 5.6 Training dynamics

`share_precise` as a function of training step is a primary figure, not a diagnostic
([Document 05 §7.5](05-mixture-of-experts.md#75-mitigations-that-stay-within-the-baseline)). The
expected shape, from the initialization analysis:

```
share_precise
   60% |*
       | *
   40% |  *
       |    **
   20% |------****------------------   <- null / balanced
       |          ******
    0% +---------------------------> step
        0                         end

   INT8 experts are near-exact at init (0.8% quantization error)
   ternary experts are severely distorted at init (54% error)
   -> the router prefers INT8 early, then relaxes as ternary latents adapt
```

If the trace does **not** relax toward 20%, the ternary experts never caught up, and the model is
effectively an INT8 MoE with dead ternary capacity — a positive H1 result for the wrong reason
([Document 05 §7.4](05-mixture-of-experts.md#74-overload)). **The trace must be inspected before H1 is
claimed.**

### 5.7 What must be in place before runs start

Routing evaluation is not a post-hoc analysis; it requires data plumbing built in advance:

- [ ] Token provenance labels (exact-task vs prose; digit vs non-digit) generated with the data and
      carried through the dataset artifact.
- [ ] Exact-task examples **not packed** into the general stream, so provenance is unambiguous
      ([Document 03 §3.3](03-training-pipeline.md#33-packing-and-the-exact-task-examples)).
- [ ] An evaluation-time hook that computes routing statistics on a labelled validation batch, not just
      during training.
- [ ] The specialization index `S`, entropies by class, and co-selection matrices all computed by the
      same code path, so training and evaluation statistics are comparable.

---

## 6. Statistical protocol: seeds, variability, and significance

### 6.1 The seed protocol

Manuscript §7.4: "Run at least three random seeds for every principal variant."

Operationalized:

```
variants : A (all-ternary), B (all-4-bit), C (MoMQGE mixed)
seeds    : {0, 1, 2} minimum; {0..4} recommended (§2.3)

runs = 3 variants x 3 seeds = 9 minimum, 15 recommended
```

**The seed must control everything**: parameter initialization, data shuffling order, and any sampling.
Using different seeds for different variants' data ordering would introduce a confound.

The same seed across variants should produce the **same data order**. This is a deliberate design
choice: it makes the comparison a paired design, which is more powerful than an unpaired one (§6.4).

### 6.2 What to report

For every metric, every variant:

```
individual seed values   :  v1, v2, v3        <- always show these
mean                     :  (v1+v2+v3)/3
standard deviation       :  sample SD (n-1 denominator)
standard error           :  SD / sqrt(n)
95% interval             :  mean ± t_{n-1, 0.975} * SE
```

With `n = 3`, `t_{2, 0.975} = 4.303` — so the 95% interval is `±4.3 * SE`, which is **wide**. This is
the honest consequence of a 3-seed protocol and should be shown rather than hidden behind a mean.

### 6.3 Comparing variants

| Comparison | Test | Notes |
|---|---|---|
| C vs A on one metric | Paired t-test over seeds (paired by seed id) | `n = 3` gives 2 degrees of freedom; power is very low |
| C vs A and C vs B | Two tests; apply a multiplicity correction | Bonferroni: compare at `alpha/2 = 0.025` |
| All three variants | One-way repeated-measures ANOVA, then post-hoc | More appropriate than three pairwise tests |
| Binary exact-match outcomes | McNemar's test on paired per-instance results | Uses instance-level pairing, which is far more powerful than seed-level |

**McNemar's test is the right tool for exact-match comparison** and is worth emphasizing. Since all
variants are evaluated on the *same* test instances, the comparison is paired at the instance level:

```
                       variant A correct
                     yes        no
variant C   yes      n_11       n_10
  correct
            no       n_01       n_00

McNemar statistic on the discordant pairs (n_10, n_01):
   chi2 = (|n_10 - n_01| - 1)^2 / (n_10 + n_01)
```

With thousands of test instances, this has real power even when seed-level tests do not. It answers
"does C get instances right that A gets wrong, more often than the reverse" — which is precisely the
question RQ1 asks.

### 6.4 Effect size, not just p-values

At `n = 3` seeds, p-values are nearly uninformative. Report **effect sizes**:

```
Cohen's d (paired) = mean(difference) / SD(difference)
absolute difference in accuracy points
relative difference in perplexity
```

A 5-point exact-match improvement with `d = 2.0` across 3 seeds is more convincing than `p = 0.06`.

### 6.5 Pre-registration discipline

The manuscript is explicit that §8.3 is "a pre-registered decision rule, not a claim that the outcome
has already occurred." To make pre-registration meaningful:

- The decision rule, the metrics, the test instances, the decoding settings, and the extraction rules
  must all be **fixed before the first primary run**.
- Any change after that point must be **documented as a change**, with the reason and the date.
- Exploratory analyses performed after seeing results must be **labelled exploratory** and not used to
  support the primary claim.

This is the difference between a confirmatory experiment and a fishing expedition, and it is the single
most important methodological property of the design.

---

## 7. Memory accounting protocol

Manuscript §5.3: *"The final report must separately disclose the quantized symbol count, packed file
size, runtime resident memory, and any scale or metadata overhead."*

### 7.1 The five numbers

Every variant must report all five, each labelled with its accounting convention:

| # | Quantity | Definition | How obtained |
|---|---|---|---|
| 1 | **Theoretical bit budget** | `sum_e N_e * b_e` with `b_ternary = 1.585` | Arithmetic on shapes |
| 2 | **Quantized symbol count** | Number of ternary symbols, INT8 values, FP16 values | Arithmetic on shapes |
| 3 | **Serialized packed bytes** | The file size of the packed artifact, including scales, padding, alignment, metadata | Offline packing + `stat` ([Document 06 §12.2](06-inference-and-decoding.md#122-a-defensible-partial-memory-measurement)) |
| 4 | **QAT resident bytes** | Peak process memory during fake-quant training | Measured (`torch.cuda.max_memory_allocated` or RSS) |
| 5 | **Inference resident bytes** | What a packed-kernel runtime would hold | **Not measurable without real kernels — report as computed, labelled as such** |

Numbers 1–3 are properties of the design. Number 4 is a property of the reference implementation and is
**larger** than number 3, because FP32 latent weights and optimizer states are resident. Number 5 is
the deployment quantity and cannot be measured in this work.

### 7.2 The breakdown table

Aggregate numbers hide the story. Per [Document 04 §9.4](04-mixed-precision-and-quantization.md#94-what-else-occupies-bytes),
report the full breakdown:

| Component | Variant A | Variant B | Variant C |
|---|---|---|---|
| Embedding (INT8 + scales) | same | same | same |
| Attention (INT8 + scales) | same | same | same |
| Routers (FP16) | `E_A * d` | `E_B * d` | `10 * d` |
| **Expert weights (packed)** | **the matched quantity** | **the matched quantity** | **the matched quantity** |
| Expert scales | — | — | — |
| Norm gains | same | same | same |
| LM head (FP16) | same | same | same |
| **Total serialized** | | | |
| **Expert share of total** | | | |

The last row is the honest disclosure. At the starter scale it is roughly **32%**
([Document 04 §9.4](04-mixed-precision-and-quantization.md#94-what-else-occupies-bytes)), which means
the matched quantity is a minority of the model. A reviewer will compute this; report it first.

Note the router row: variant A with 16 experts has a larger router (`256 * 16`) than C (`256 * 10`). A
small difference (12 KB across 4 layers) but it is a genuine consequence of different `E` and belongs
in the table.

### 7.3 Convention disclosure

Every memory number in the paper must state its convention. A sentence form that works:

> Expert-memory budgets are matched under **physical INT2 packing** (2 bits per ternary symbol):
> variant A uses 16 ternary experts, variant B uses 8 four-bit experts, and variant C uses 2 INT8 plus
> 8 ternary experts, all at 32 bit-units per weight position. Under **information-theoretic**
> accounting at `log2(3) = 1.585` bits per ternary symbol, the corresponding counts are ≈18 and ≈7,
> and variant C's budget (28.68 units) exceeds A's (28.53) by 0.5% and B's (28.0) by 2.4%.

Recommendation from [Document 04 §9.3](04-mixed-precision-and-quantization.md#93-computing-the-three-budgets-for-momqge):
**use physical INT2 accounting as the primary convention**, because the budgets match exactly there,
and report theoretical accounting as a sensitivity check.

### 7.4 Scale and metadata overhead

Per-tensor ternary scales are negligible (96 FP32 scalars total). Per-output-channel INT8 scales are
not: 1,280 FP32 scalars per precise expert, ~41 KB across the model. Against a 3.15 MB INT8 expert
pool that is **1.3% overhead** — small but real, and it must be in the serialized count.

INT2 packing has an alignment cost: 393,216 symbols per expert is divisible by 4, so no padding is
needed for the starter shapes. **Verify this rather than assuming it** — a `d_ff` change could break the
alignment and silently add padding.

---

## 8. Latency and throughput protocol

### 8.1 The gating condition

Manuscript §8.2: *"Only measured with implemented packed kernels; fake quantization is not a speed
result."* And H3: fake-quantization experiments "will not, by themselves, demonstrate inference
speedups."

**Therefore: if no packed kernel exists, no latency result is reported.** Not a caveat, not a
preliminary number — no number. The fake-quant reference is *slower than FP16* by construction
([Document 06 §1.2](06-inference-and-decoding.md#12-why-this-matters-enormously-for-momqge)), and
reporting it as a latency result would be actively misleading.

What *can* be reported without kernels:

| Quantity | Status |
|---|---|
| Serialized packed bytes (§7) | Yes — computed offline |
| Per-step weight-read bytes by routing case | Yes — arithmetic ([Document 06 §4.5](06-inference-and-decoding.md#45-active-weight-reads-per-decode-step)) |
| FLOPs per token | Yes — arithmetic |
| Active parameter count | Yes — arithmetic |
| **Wall-clock latency** | **No** |
| **Throughput** | **No** |
| **Peak deployed memory** | **No** |

Manuscript §3 makes the same point about FLOPs: *"FLOPs or active parameter counts are not a substitute
for measured end-to-end latency."* Report them as **arithmetic**, clearly labelled, never as
performance.

### 8.2 The byte-traffic finding that does not need kernels

[Document 06 §4.5](06-inference-and-decoding.md#45-active-weight-reads-per-decode-step) derives
something worth foregrounding, because it is a real result obtainable by arithmetic alone:

```
at the starter scale with V = 16k and an untied FP16 head:

   LM head                 :  8.19 MB per decode step   (80%+ of traffic)
   attention weights       :  1.05 MB
   expert pool, both ternary:  0.79 MB
   expert pool, both INT8   :  3.15 MB
   embedding, router, norms :  ~0.02 MB
```

Routing between the two expert extremes moves total per-step traffic by **±12%**, while the FP16 head
accounts for over 80%. So at the starter scale, **expert precision allocation is nearly irrelevant to
decode latency.**

This is not a failure of the design — it is a consequence of the small scale and the untied head, and it
inverts at larger `d` where the expert pool dominates
([Document 06 §4.5](06-inference-and-decoding.md#45-active-weight-reads-per-decode-step)). But it must
be stated, because it bounds what RQ4 can conclude at this scale and because it motivates the LM-head
quantization ablation.

### 8.3 Protocol for when kernels do exist

If a packed-kernel implementation is built, measure:

| Metric | Definition | Conditions to report |
|---|---|---|
| TTFT | Time to first token (prefill) | Prompt length, batch size |
| ITL | Inter-token latency (decode, mean and p99) | Generated length, batch size |
| Throughput | Tokens/second aggregate | Batch size, concurrency |
| Peak memory | `max_memory_allocated` | Phase (prefill/decode), batch size |
| Kernel breakdown | Time in INT8 GEMM vs ternary GEMM vs dispatch vs attention | Per layer type |

Requirements:

- **Warmup** of at least 10 iterations before timing; exclude the first.
- **Repeat** ≥ 30 iterations; report mean and p99, not just mean.
- **Fix clocks** if possible (GPU clock throttling produces multi-percent noise).
- **Report hardware exactly**: device model, driver version, framework version, kernel library version.
- **Compare against an FP16 dense baseline of matched active parameters**, not just against variants A
  and B — otherwise "faster than all-ternary" is unanchored.
- **Report the routing mix** alongside latency, since per-step traffic depends on it
  ([Document 06 §1.3](06-inference-and-decoding.md#13-a-second-order-moe-effect)).

### 8.4 The bandwidth-vs-storage distinction

A finding available to the design that is worth measuring carefully if kernels exist:

- Ternary experts are **cheaper to store** (4x smaller packed than INT8).
- Ternary experts are **cheaper to read** per byte of weight.
- But ternary matmul may need **unpacking**, which costs compute.

So the question "is ternary faster" has no a priori answer — it depends on whether the kernel is
bandwidth-bound (ternary wins) or compute-bound (unpacking may lose). At decode, batch 1, everything is
bandwidth-bound, so ternary should win. At prefill or large batch, the answer could flip. **Measure
both phases separately.**

---

## 9. The pre-registered success criterion

Manuscript §8.3, restated operationally.

### 9.1 The rule

> The primary hypothesis is supported only if variant C improves exact-task accuracy relative to both A
> and B, while its general validation loss remains within the observed seed-level variability of the
> best baseline.

Decomposed into testable conditions:

```
CONDITION 1 (exact-task superiority):
    acc_C > acc_A   AND   acc_C > acc_B
    on the primary exact-task metric (held-out arithmetic exact match, L2 split)
    with the difference exceeding the paired seed-level noise
    -> test: McNemar on paired instances (§6.3), plus effect size across seeds (§6.4)

CONDITION 2 (general quality non-inferiority):
    |L_val_C - min(L_val_A, L_val_B)|  <=  spread of the best baseline across seeds
    where spread = max - min over seeds (honest at n=3; §2.3)

H1 SUPPORTED  <=>  CONDITION 1 AND CONDITION 2
```

### 9.2 The trade-off case

> If C improves exact-task accuracy but materially worsens general loss, the result is a trade-off
> rather than an unqualified success.

"Materially" must be defined before runs, or the judgment is post-hoc. Proposal:

```
material worsening = L_val_C exceeds the best baseline's seed range by more than
                     the baseline's own seed range width
i.e. the degradation is larger than the run-to-run noise
```

If Condition 1 holds and Condition 2 fails by less than this threshold, report as a **trade-off** with
both numbers, and state the exchange rate (accuracy points per unit of validation loss). That is a
legitimate and interesting result — it says mixed precision buys exactness at a measurable cost in
general fluency.

### 9.3 The specialization condition

> If the router does not use the precise group differently from the ternary group, the specialization
> hypothesis is not supported even if the mixed model happens to score better.

```
CONDITION 3 (specialization, tests H2):
    S = share_precise(exact tokens) - share_precise(prose tokens)  >  0
    with S's seed-level spread not containing 0

H2 SUPPORTED  <=>  CONDITION 3
```

Conditions 1–2 and Condition 3 are **independent**. Report the 2×2 outcome table of §1.3 with the
measured values in each cell.

### 9.4 Decision table

| Cond. 1 | Cond. 2 | Cond. 3 | Verdict |
|---|---|---|---|
| ✓ | ✓ | ✓ | **H1 and H2 supported.** The design works as intended |
| ✓ | ✓ | ✗ | **H1 supported, H2 not.** Mixed precision helps, but not via learned routing — likely because INT8 experts are intrinsically better. Report the routing trace to check for overload ([Document 05 §7.4](05-mixture-of-experts.md#74-overload)) |
| ✓ | ✗ | ✓ | **Trade-off.** Specialization occurs and buys exactness at a general-quality cost. Report the exchange rate |
| ✓ | ✗ | ✗ | **Weak.** Better exactness, worse general loss, no specialization. The mixed inventory is simply differently-capable, not adaptively allocated |
| ✗ | any | ✓ | **H2 supported, H1 not.** The router specializes but specialization does not help. Informative — it says the precise group is not where exact-task capability lives at this scale |
| ✗ | any | ✗ | **Both falsified.** The premise does not hold at this scale. Report the scale-transfer caveat (§14) |

### 9.5 What is *not* a success criterion

To be explicit about what cannot support H1:

- A lower *training* loss. Overfitting produces this trivially.
- A better result on a metric not pre-registered. Post-hoc metric selection is fishing.
- A better result at one seed. Seed variability is the whole point of the protocol.
- A better result on L1 (random-instance) exact-match only, with L2/L3 failing. That pattern indicates
  memorization, not capability.
- A faster runtime from the fake-quant implementation. Not a valid measurement (§8.1).
- A better result where the routing trace shows precise-group starvation. The mechanism was never
  engaged ([Document 05 §7.3](05-mixture-of-experts.md#73-starvation)).

---

## 10. Ablation evaluation

Manuscript §9, with the measurement each ablation requires.

| Ablation | Values | Primary metric | Secondary metric | What a null result means |
|---|---|---|---|---|
| Precise-group precision | INT8 vs FP16 vs 4-bit | Exact-match accuracy | `L_val`; quantization error per expert | INT8 is the right point on the curve — a clean, useful finding |
| Precise memory share | 10%, 25%, 50% | Exact-match accuracy | `L_val`; serialized expert bytes | **The precision allocation does not matter** — the most damaging outcome for the premise (§11.3 of Document 07) |
| Ternary pool size | 8, 16, 32, 64 at fixed memory | `L_val`; exact-match | Data-per-expert ratio | Saturation is early; more cheap capacity does not help at this token budget |
| Attention precision | INT8 vs ternary | `L_val` | Exact-match; attention-score perturbation | The precision floor for shared components is lower than assumed — a bigger memory story becomes available |
| Routing policy | Global vs two-stage vs per-group balance | Specialization index `S` | Exact-match | **Learned** allocation does not emerge; an architectural guarantee is needed. Falsifies the "precision-blind router" premise |
| Aggregation precision | FP16 vs FP32 accumulation | `L_val` | Numerical difference magnitude | FP16 aggregation is adequate — confirms the baseline contract |

Three ablations not in the manuscript that the preceding documents motivate:

| Proposed ablation | Motivation | Source |
|---|---|---|
| **LM head precision** (FP16 vs INT8) | The head is the largest unquantized tensor and 80%+ of decode byte traffic at starter scale | [Document 04 §10.5](04-mixed-precision-and-quantization.md#105-lm-head-fp16), [Document 06 §4.5](06-inference-and-decoding.md#45-active-weight-reads-per-decode-step) |
| **Dense matched-active-parameter baseline** | At 25M parameters, does MoE help at all versus a dense FFN of matched active size? Preempts a fundamental objection | [Document 05 §12](05-mixture-of-experts.md#12-ablations-and-what-each-would-show) |
| **Task-marker diagnostic** | Separates "the router cannot learn the mapping" from "the signal is too weak to find" | [Document 02 §11.2](02-tokenization-and-embeddings.md#112-should-momqge-use-explicit-task-markers) |

The dense baseline is the most important of the three. Without it, a reviewer can fairly ask whether
the entire MoE framing is doing any work at this scale. One extra variant, and it preempts the
objection.

Ablation protocol: **change one factor at a time**, after the baseline A/B/C comparison is complete, as
the manuscript specifies. Each ablation needs ≥3 seeds to be interpretable, so the full ablation plan is
18–30 runs on top of the 9–15 primary runs.

---

## 11. Standard benchmark suites and their relevance

Manuscript §8.2 does not name external benchmarks. This section assesses whether any are usable at the
starter scale.

### 11.1 The capability floor problem

MoMQGE's starter configuration is `L = 4`, `d = 256`, ~25M parameters, trained on ~1B tokens of
simple text. Standard LLM benchmarks are designed for models 100–10,000x larger.

| Benchmark | What it measures | Usable at ~25M params? |
|---|---|---|
| MMLU | 57-subject multiple choice, broad knowledge | **No.** Requires billions of parameters and web-scale pretraining. Floor performance ≈ 25% (chance over 4 options) |
| HellaSwag | Commonsense sentence completion | **No.** Same |
| GSM8K | Grade-school math word problems, 8 reasoning steps | **No.** Requires instruction following and multi-step reasoning far beyond this scale |
| HumanEval | Python function synthesis from docstrings | **No.** Requires real code capability |
| ARC / WinoGrande | Commonsense reasoning | **No** |
| LAMBADA | Single-token prediction requiring long-range context | **Marginal.** A pure LM task; may be above the floor but the context (1024+) exceeds `T = 256` |
| WikiText-103 PPL | Held-out perplexity | **Yes**, if WikiText is the training corpus — but it is then validation loss, not an external benchmark |
| Penn Treebank PPL | Held-out perplexity | **Yes**, as an out-of-domain generalization probe |

**Conclusion: no standard capability benchmark is usable.** Every one would return floor-level scores
for all three variants, producing zero discrimination and a table of meaningless 25%s.

### 11.2 What to do instead

The manuscript's approach is correct and should be defended explicitly rather than apologised for:

1. **Held-out perplexity on the training distribution** — the general-quality metric.
2. **Out-of-domain perplexity** (e.g. Penn Treebank if trained on TinyStories) — a cheap generalization
   probe that requires no new infrastructure and is above the floor because it is a pure LM task.
3. **Synthetic exact tasks with stratified difficulty** — calibrated by pilot runs so baselines land in
   the 20–80% range (§4.2).
4. **Bits-per-byte** for tokenizer-independent interpretability (§2.2).

A statement that should appear in the paper:

> Standard capability benchmarks (MMLU, HellaSwag, GSM8K, HumanEval) are not reported. At the starter
> scale all variants fall below the discrimination floor of these suites, so they cannot separate the
> precision conditions. Evaluation uses held-out perplexity, out-of-domain perplexity, and calibrated
> synthetic exact tasks whose difficulty is verified by pilot runs to lie within the models' sensitive
> band.

This is a stronger position than reporting a table of 25%s, and reviewers familiar with small-model
research will accept it.

### 11.3 Benchmarks that become usable on the scale-up path

If [Document 07 §13.1](07-scaling-and-parallelism.md#131-stage-1-a-meaningful-single-gpu-model) stage 1
(~150–250M parameters, `T = 1024`) is reached:

| Benchmark | Usable? |
|---|---|
| LAMBADA | Yes |
| GSM8K (few-shot) | Marginal — likely still at or near floor |
| HumanEval | Marginal |
| MMLU | Still no; needs ~1B+ parameters |

Benchmark usability is a function of scale, and the choice of suite should be revisited at each stage
rather than fixed once.

---

## 12. Human evaluation

### 12.1 Is it warranted?

For MoMQGE's hypotheses, **mostly no**:

| Hypothesis | Human evaluation useful? |
|---|---|
| H1 (exact-task accuracy) | **No.** Exact match is objective and automated. Human judgment adds noise and cost |
| H2 (routing specialization) | **No.** Not observable by a human reader |
| General quality | **Marginally.** Perplexity correlates well with human fluency judgments at fixed scale |
| Qualitative difference in generation style between variants | **Yes**, as a small supplementary study |

### 12.2 A minimal protocol if pursued

If a qualitative comparison is wanted — e.g. "does variant C produce noticeably better code or
arithmetic explanations" — the minimum credible protocol:

```
1. Sample 50 prompts from the held-out set, stratified by task type
2. Generate from all three variants with IDENTICAL decoding settings (greedy)
3. Blind and randomize: raters see "Response A/B/C" with no variant identity
4. Raters judge on a fixed rubric: correctness (binary), fluency (1-5), usefulness (1-5)
5. >= 3 raters per item; report inter-rater agreement (Krippendorff's alpha or Fleiss' kappa)
6. Report per-variant means with CIs, and the agreement statistic
```

Requirements that are easy to skip and must not be:

- **Blinding.** If raters know which is the proposed method, the result is worthless.
- **Inter-rater agreement.** Without it, there is no evidence the rubric is being applied consistently.
- **Identical decoding settings.** Different sampling produces different quality for reasons unrelated
  to the model.
- **The same prompts for all variants.** Paired comparison, as in §6.

### 12.3 Cost-benefit

At the prototype stage, human evaluation is expensive and low-power. **The recommendation is to skip it
for the primary paper** and revisit at scale-up, where qualitative differences become perceptible. If a
reviewer requests it, the protocol above is the minimum defensible version.

---

## 13. Safety and behavioural evaluation

### 13.1 Applicability

MoMQGE's manuscript does not discuss safety. At ~25M parameters trained on TinyStories and synthetic
arithmetic, the model has **no meaningful capacity for harmful generation** — it cannot produce
coherent instructions for anything, dangerous or otherwise. A full safety evaluation would be
performance art.

That said, three items are genuinely applicable and worth including:

### 13.2 Applicable checks

| Check | Why it applies | How |
|---|---|---|
| **Training data provenance and license** | TinyStories is synthetic; WikiText-103 is derived from Wikipedia (CC BY-SA). If web-crawled data is added, provenance becomes a real obligation | Record in the run manifest ([Document 03 §11.4](03-training-pipeline.md#114-the-run-manifest)) |
| **Memorization / PII leakage** | Small models trained to convergence on small corpora memorize. If any real-text corpus is used, verbatim memorization of rare sequences is measurable | Canary strings: insert unique synthetic sequences at a known rate and measure recall |
| **Reproducibility and disclosure integrity** | The primary research-ethics risk in this project is not harmful output — it is **overclaiming**. Reporting fake-quant results as speed results, or conflating bit-accounting conventions, would be a scientific-integrity failure | The disclosure protocols of §7, §8, and §9 exist precisely for this |

The third is the important one. The manuscript's own framing — "a research design, not a report of
completed experiments" — is the ethical stance, and the evaluation protocol's job is to make it
operational.

### 13.3 What would become applicable at scale

If MoMQGE scales per [Document 07 §13](07-scaling-and-parallelism.md#13-the-momqge-scale-up-path) and
trains on web text:

- Standard toxicity and bias benchmarks.
- Refusal behaviour on harmful requests.
- Memorization of personal data, measured properly.
- Model-card documentation.

None of these are in scope now, and saying so explicitly is better than omitting the topic.

---

## 14. Threats to validity

Manuscript §11, expanded with the specific measurement consequence of each.

| Threat | Mechanism | Measurement consequence | Mitigation |
|---|---|---|---|
| **Router collapse** | One expert takes nearly all traffic | Variant C degenerates to a single-expert model; H1 untestable | Balance loss; `frac_e` telemetry; inspect before reporting ([Document 05 §6.1](05-mixture-of-experts.md#61-the-failure-it-prevents)) |
| **Precise-group starvation** | The INT8 pool receives ~0 traffic | C behaves like A; a negative H1 result is a **mechanism failure, not a hypothesis refutation** | `share_precise(step)` trace from step 0; do not report negative H1 without it ([Document 05 §7.3](05-mixture-of-experts.md#73-starvation)) |
| **Precise-group overload** | The INT8 pool takes most traffic | C behaves like an INT8 MoE; a positive H1 result is for the **wrong reason** | Same trace; check relaxation toward 20% ([Document 05 §7.4](05-mixture-of-experts.md#74-overload)) |
| **Task-to-precision assumption** | Arithmetic/code may not need INT8 | H1 fails for a reason unrelated to routing | This *is* the hypothesis. A clean negative is a valid result |
| **Fake-quantization gap** | Fake quant ≠ packed-kernel rounding, memory traffic, latency | RQ4 unanswerable; H3 is the commitment not to claim otherwise | §8.1; report only computed byte counts |
| **Bit-accounting ambiguity** | 1.585 vs INT2 vs native width | Budget matching invalid; variants not actually matched | §7.3; one stated primary convention |
| **Scale-transfer risk** | A 25M prototype may not predict billion-parameter behaviour | All conclusions bounded to the prototype | State the bound explicitly; §11.2 of Document 07 |
| **Benchmark leakage** | Test instances too similar to training | Inflated exact-match for all variants, possibly unequally | L1/L2/L3 splits (§3.3); hash-based leakage checks (§3.4) |
| **Narrow tasks** | Synthetic addition may not proxy real exact computation | External validity limited | Report as a limitation; do not generalize the claim |
| **Hardware dependence** | Real throughput depends on kernels, bandwidth, batch, ISA | Any latency number is hardware-specific | Report hardware exactly; §8.3 |
| **Tokenizer confound** *(new)* | Chunked number tokenization makes arithmetic unrepresentable | All variants at floor; RQ1 unanswerable | Digit-splitting verification ([Document 02 §6.1](02-tokenization-and-embeddings.md#61-number-tokenization--the-arithmetic-killer)) |
| **Vocabulary confound** *(new)* | Non-expert memory is 2–4x the expert pool | The "matched memory" claim covers a minority of the model | Report the full breakdown (§7.2); consider `V = 8k` |
| **LR-tuning asymmetry** *(new)* | Ternary training may need a different LR | C wins or loses for optimization reasons, not precision reasons | Symmetric per-variant sweep, disclosed ([Document 03 §7.5](03-training-pipeline.md#75-schedule-and-the-pre-registered-comparison)) |
| **Balance-loss `E`-scaling** *(new)* | `L_balance` pressure scales with `E`, which differs by variant | Variants experience different balancing pressure | §6.5 of Document 05 |
| **Capability floor** *(new)* | The task may be too hard for any variant at this scale | Zero discrimination; all variants at 0% | Pilot run to calibrate difficulty ([Document 03 §2.2](03-training-pipeline.md#22-why-corpus-choice-is-an-experimental-design-decision)) |
| **Non-determinism in MoE aggregation** *(new)* | Atomic scatter-add ordering varies | Exact-match scores vary across identical runs | Batch size 1, deterministic aggregation ([Document 06 §9.5](06-inference-and-decoding.md#95-determinism)) |

### 14.1 The two threats that most endanger the experiment

Ranked by the probability that they silently invalidate a result:

1. **Tokenizer confound.** If numbers are chunked, no variant can do arithmetic, and the experiment
   measures noise. It is cheap to check ([Document 02 §13](02-tokenization-and-embeddings.md#13-recommendation-for-the-starter-prototype)
   tests T2–T4) and catastrophic if missed.

2. **Capability floor.** If the exact tasks are too hard for a 4-layer 256-wide model, all variants score
   near zero and there is nothing to compare. Also cheap to check — a pilot run — and also fatal.

Both are detectable **before** the main experiment, for the cost of a few hours. Neither is detectable
afterward. **Run the pilots first.**

---

## 15. The results-report template

A structure that makes the disclosure requirements automatic. Every results document should follow it.

```
1. RUN PROVENANCE
   git commit, library versions, hardware (exact device model, driver, memory)
   tokenizer artifact hash, dataset artifact hash, split seeds
   full resolved config for every variant
   LR sweep: grid, selection metric, selected value per variant
   lambda_balance per variant and the E-scaling treatment
   accounting convention used for all memory numbers

2. WHAT WAS MEASURED, AND WHAT WAS NOT
   explicit statement: quality under fake quantization; no latency or throughput claimed
   explicit statement: which memory numbers are computed vs measured

3. PARAMETER AND MEMORY ACCOUNTING
   measured parameter count per variant (not the ~20M estimate)
   the five memory numbers of §7.1, each labelled
   the full component breakdown table of §7.2, including the expert share of total

4. GENERAL QUALITY
   L_val and PPL and BPB per variant, per seed (individual values shown)
   mean, SD, SE, 95% interval
   validation curves (figure), not just final values
   best-vs-final stated, with the pre-registered choice identified

5. EXACT TASKS
   task specification table (§3.1)
   extraction rule, verbatim
   decoding settings, verbatim
   aggregate exact match per variant, per seed
   STRATIFIED tables: by digit count, by carry count
   L1 / L2 / L3 splits reported separately
   code: rubric, parse rate, exact/normalized match, edit distance
   sample sizes and binomial CIs

6. ROUTING
   share_precise(step) trace per variant (figure)
   share_precise global, and conditioned on token class
   specialization index S per layer, per seed, with spread
   router entropy by input class
   co-selection matrices
   per-expert frac_e and prob_e final values
   explicit statement: was the mechanism engaged? (starvation / overload check)

7. STATISTICAL ANALYSIS
   tests used, with degrees of freedom
   McNemar on paired instances for exact-match comparisons
   effect sizes, not only p-values
   multiplicity correction applied

8. SUCCESS CRITERION EVALUATION
   Condition 1 / 2 / 3 each evaluated with its numbers
   the §9.4 decision-table cell that applies
   the verdict, stated in the manuscript's own terms

9. ABLATIONS
   one factor at a time; each with >= 3 seeds
   clearly separated from the primary comparison

10. LIMITATIONS
    the §14 threats that apply, with which were checked and how
    explicit statement of what the prototype cannot show

11. ARTIFACTS
    raw generations for exact-task evaluation (retained)
    run manifests
    logs and telemetry
```

Item 6's "was the mechanism engaged" is the gate. If the answer is no, the H1 verdict must say so
regardless of the accuracy numbers.

---

## 16. v2: Learnable-precision evaluation (proposed)

**Status: PROPOSED.** Not implemented. §1–§15 describe the v1 evaluation protocol, which remains the
reference and applies unchanged to the **Baseline**. Source:
[`010-update_arch.md`](010-update_arch.md).

### 16.1 The v2 dashboard

The proposal's evaluation dashboard, with each metric mapped to the section that defines it. Every
item MUST be recorded **at every checkpoint**, not only at the end.

| Metric | What it tells us | Defined in |
|---|---|---|
| Validation perplexity | Language quality | §2.2 |
| Expert utilization | Balance of use | §5, [Document 05 §9](05-mixture-of-experts.md) |
| **Precision distribution** | The learned choices | [§16.2](#162-precision-distribution) |
| Router entropy | Routing concentration | §5.4 |
| **Precision entropy** | How decided the precision choice is | [§16.3](#163-precision-entropy) |
| Gradient norm / expert | Gradient reach | [Document 03 §11.1](03-training-pipeline.md) |
| **Actual model size** | Storage cost | [§16.6](#166-extended-memory-accounting) |
| Tokens/sec | Execution speed | §8 (gated; see §16.6) |
| Peak VRAM | Training cost | §7.1 number 4 |

Two of these are genuinely new (`Precision distribution`, `Precision entropy`); one is an existing
metric that acquires a new failure mode in v2 (`Expert utilization`, see §16.5); and one
(`Actual model size`) must be redefined because "size" is no longer a fixed property of the
architecture.

### 16.2 Precision distribution

**Report the learned allocation by name, per expert, per layer.** A table of the form:

```
layer 0:  e0=ternary  e1=int8   e2=ternary  e3=int4  ...  e9=ternary
layer 1:  ...
```

This is not optional formatting. As established in
[Document 04 §14.7](04-mixed-precision-and-quantization.md), `ternary` and `int2` are
**storage-identical** — both pack to 2 bits per weight. A byte total alone therefore cannot
distinguish an all-`ternary` pool from an all-`int2` pool, even though they differ by `0.415` bits per
weight under theoretical accounting and use different quantizer operators. Any v2 report that gives
only bytes has discarded the primary result.

Also report, per expert: the full `P(b|e)` vector, not only the argmax. A distribution of
`[0.34, 0.33, 0.17, 0.16]` and one of `[0.95, 0.02, 0.02, 0.01]` both show `ternary` as the choice and
mean very different things about whether Stage 4's hard selection is safe.

### 16.3 Precision entropy

```
H_e = -sum_b P(b|e) log P(b|e)        over the 4 precision choices
```

| Quantity | Maximum | Notes |
|---|---|---|
| Precision entropy `H_e` | `ln 4 = 1.386` | Over `{ternary, int2, int4, int8}` |
| Router entropy | `ln 10 = 2.303` | Over the 10 experts (§5.4) |

**These two MUST NOT be plotted on the same axis or compared numerically.** They are entropies over
different random variables with different support sizes. The proposal's dashboard lists both, and
nothing in it suggests they are comparable — but a shared "entropy" axis in a figure would invite
exactly that error.

Interpretation:

| `H_e` | Meaning |
|---|---|
| `≈ 1.386` | Uniform. The controller has not decided. Expected during Stage 1 and early Stage 2 |
| Low, decreasing over Stage 3 | The controller is committing. This is the intended trajectory |
| `≈ 0` early in Stage 3 | **Precision saturation** — the precision LR is too high relative to the temperature ([Document 03 §14.6](03-training-pipeline.md)) |
| `≈ 0` with every expert at `int8` | **Precision collapse** — the failure the proposal names as risk 1 |

The last two rows are the reason entropy must be logged **from the first step of Stage 3**: a collapse
that happens in the first few hundred steps is invisible in an end-of-training value.

### 16.4 Router entropy

§5.4's definition and interpretation are unchanged. One v2-specific addition: the router entropy
baseline is **not** the same as v1's. A linear router at standard initialization is close to uniform;
an MLP router with two GELU layers is not ([Document 05 §13.9](05-mixture-of-experts.md)). So
"router entropy starts near `ln 10`" is a v1 expectation, not a v2 one. Report the step-0 value for
both Baseline and E1 rather than assuming they match.

### 16.5 Expert utilization, jointly with precision

In v1, `frac_e` answers "is this expert used?" In v2 that is no longer sufficient: an expert can be
heavily used *and* cheap, or heavily used *and* expensive, and the two have opposite implications for
the budget. **Report a joint table, not two separate ones:**

| Expert | `frac_e` | `b*(e)` | Physical bits | Contribution to pool budget |
|---|---|---|---|---|
| 0 | | | | |
| ... | | | | |
| 9 | | | | |
| **Total** | 1.0 | — | — | |

A useful derived quantity is the **traffic-weighted mean precision**:

```
mean_bits_traffic = sum_e frac_e * c_physical(b*(e))
```

which is the number that actually determines decode-step weight traffic, and is *not* the same as the
unweighted pool average `sum_e c(b*(e)) / E`. Under v1 these coincide only because the two INT8
experts and eight ternary experts are fixed by index. In v2 they can diverge sharply: a pool with one
`int8` expert carrying 80% of traffic and nine `ternary` experts carrying 20% has an unweighted mean
of `(8 + 18) / 10 = 2.6` bits but a traffic-weighted mean of `0.8 * 8 + 0.2 * 2 = 6.8` bits. Reporting
only the unweighted mean would understate the cost by 2.6x.

### 16.6 Extended memory accounting

§7's five numbers are unchanged and MUST all still be reported. v2 adds **two non-expert terms** that
do not exist in v1, plus a redefinition of the expert term.

**New term 1 — the MLP router.** Derived in [Document 01 §13.4](01-architecture-overview.md):

```
v1 router : 10,240  params * 2 B =  20,480 B = 0.020 MB
v2 router : 399,912 params * 2 B = 799,824 B = 0.800 MB
delta                        = 779,344 B = 0.779 MB
```

Against the v1 serialized total (~19.9 MB) and cheapest per-step traffic (~10.0 MB):

```
779,344 / 19,900,000 = 3.9%    of serialized model size
779,344 / 10,047,000 = 7.8%    of cheapest per-step weight traffic
```

The router row in §7.2's breakdown table MUST be updated for v2 runs. §7.2's existing note — that
variant A's router is larger than C's because `E` differs — generalizes: **v2's router is 39x v1's**,
which is far larger than any `E`-driven difference in the v1 matrix.

**New term 2 — the precision controller.** `E * 4 = 40` parameters, FP32, `160 B` under the per-model
reading ([Document 01 §13.6](01-architecture-overview.md) D1). Negligible in bytes; it MUST still
appear, because a component that is omitted from the accounting is a component that cannot be audited.

**Redefined term — expert bytes.** In v1 the expert-pool bytes are fixed by architecture. In v2 they
are a *learned outcome*, so the memory report MUST state which allocation it is reporting and whether
that allocation is soft-phase or hard-selected. Per-expert bytes, for the 8 expert slots read per
decode step (`k = 2` experts x 4 layers):

| Pool allocation | Bytes per expert | Bytes per decode step (8 slots) |
|---|---|---|
| all `ternary` | `98,304 + 12 = 98,316` | `786,528 B = 0.787 MB` |
| all `int2` | `98,304 + 5,120 = 103,424` | `827,392 B = 0.827 MB` |
| all `int4` | `196,608 + 5,120 = 201,728` | `1,613,824 B = 1.614 MB` |
| all `int8` | `393,216 + 5,120 = 398,336` | `3,186,688 B = 3.187 MB` |

Two consequences worth stating plainly:

1. **The router delta is a constant; the expert spread is unchanged.** `0.779 MB` is added to every
   decode step regardless of what is learned, while the expert-driven range stays
   `3,186,688 - 786,528 = 2,400,160 B = 2.400 MB`. Because the constant is added to a fixed spread,
   the spread *as a fraction of total* shrinks (from ~23.9% to ~22.2% of the cheapest per-step total).
   A v2 model therefore looks marginally *less* precision-sensitive in relative terms while being
   absolutely more expensive at every step.
2. **The FP16 LM head still dominates.** At 8.192 MB it is ~75.7% of the cheapest v2 per-step total
   (vs ~81.5% in v1). The expert pool — the thing v2 is about — remains a minority of the model. §7.2's
   "report the expert share of total" requirement is unchanged and still uncomfortable.

**Gating is unchanged.** §8.1's rule stands: **no latency, throughput, or deployed-memory number may
be reported from the fake-quant implementation**, and the soft-mixture forward pass is not an
executable quantized representation either. Tokens/sec and peak VRAM in the v2 dashboard are
*training-time* quantities and MUST be labelled as such.

### 16.7 The precision-budget constraint

The constraint v2 is built to satisfy, in reporting form:

```
c_theoretical = [ 1.585, 2, 4, 8 ]        c_physical = [ 2, 2, 4, 8 ]
                     ternary int2 int4 int8

B_e           = sum_b P(b|e) * c_b                      # expected cost for expert e
pool_budget   = sum_e u_e * B_e
L_budget      = ( pool_budget - B_target )^2
```

Every v2 memory and budget number MUST state:

1. **Which cost vector** was used — theoretical or physical. The v1 convention (physical INT2 primary,
   theoretical secondary) is unchanged; v2 simply has four entries instead of two.
2. **Which `u_e` reading** was used — per-slot (`frac_e`) or pool inventory (`1`). This is decision D5
   and it changes `L_budget` by ~60x at initialization
   ([Document 03 §14.5](03-training-pipeline.md)).
3. **The `B_target` value and its units.**
4. **Whether the budget is soft-phase or hard-selected.**

Reference budgets at `E = 10`, from [Document 04 §14.7](04-mixed-precision-and-quantization.md):

| Allocation | Theoretical | Physical |
|---|---|---|
| v1 Baseline (8 `ternary` + 2 `int8`) | 28.68 | 32 |
| all `ternary` | 15.85 | 20 |
| all `int2` | 20.00 | 20 |
| all `int4` | 40.00 | 40 |
| all `int8` | 80.00 | 80 |

The v1 Baseline row is the anchor: v2 can be initialized to reproduce it exactly and then deviate
under the budget loss. **A v2 run whose final pool budget exceeds the Baseline's is not a
precision-reduction result**, regardless of what its perplexity says.

### 16.8 The soft-to-hard gap protocol

This is the measurement that decides whether a v2 result is real. The proposal names it as risk 4 and
states the gate: "we do not consider the experiment successful until we re-evaluate the model after
Hard Selection using actual quantization."

Three evaluations are required, on the same validation set, with the same settings:

```
A  soft-phase      : W_eff,e = sum_b P(b|e) Q_b(W_e)      (Stage 3 checkpoint)
B  hard-selected   : W_eff,e = Q_{b*(e)}(W_e)             (Stage 4, no fine-tune)
C  hard + fine-tune: same as B, after the Stage-4 fine-tune

gap      = L_val(B) - L_val(A)
recovery = L_val(B) - L_val(C)
```

| Observation | Interpretation |
|---|---|
| `gap` small, `recovery` small | The soft phase was honest. **The only clean success** |
| `gap` large, `recovery` small | The soft mixture was carrying the quality. **The result is an artifact** — this is the failure the proposal warns about |
| `gap` large, `recovery` large | The soft phase found a good allocation that needed re-adaptation. Legitimate, but the deployed model is C, not A — report C |
| `gap` negative | Hard selection is *better* than the mixture. Possible (the mixture is a compromise), but it should be treated as suspicious and checked for a bug in the mixture implementation |

**Report B and C, never A, as the model's quality.** A is a research diagnostic. Reporting A as the
result is the single most likely way for a v2 claim to be wrong.

### 16.9 The pre-registered v2 criteria

The proposal's central test, verbatim:

> Does MoMQGE-LP achieve validation quality close to the INT8 Baseline, with a lower average precision?

Decomposed, in the style of §9.1:

```
V1 (quality non-inferiority):
    |L_val(v2 hard) - L_val(Baseline)|  <=  spread of the Baseline across seeds
    evaluated on B or C from §16.8, NEVER on A

V2 (precision reduction):
    traffic-weighted mean physical bits (v2, hard)  <  Baseline's 32/10 = 3.200 bits per slot
    AND the reduction exceeds the seed-level spread

V3 (soft-to-hard closure):
    gap = L_val(B) - L_val(A)  <=  spread of the Baseline across seeds

V2 SUPPORTED  <=>  V1 AND V2 AND V3
```

**The "INT8 Baseline" does not exist in either run matrix.** This is a blocking gap. The v1 matrix
has variants A (all-ternary), B (all-4-bit) and C (2 INT8 + 8 ternary); the v2 matrix has Baseline and
E1–E4. None of them is an all-INT8 expert pool. An all-INT8 pool at `E = 10` would cost `80` physical
bit-units against the Baseline's `32` — **2.5x the budget**, so it cannot be a matched comparison.
Two resolutions, and one must be chosen before runs:

1. **Add an all-INT8 reference run, explicitly labelled as not budget-matched.** It answers "how much
   quality does the precision budget cost?" but not "is v2 efficient?".
2. **Restate the criterion against the v1 Baseline (variant C).** This is budget-matched and is what
   the v2 matrix is designed for. The phrasing becomes "close to the *mixed-precision* Baseline, at
   lower average precision."

Resolution 2 is recommended, because it keeps the comparison inside a single matched budget. Whichever
is chosen MUST be pre-registered.

### 16.10 New threats to validity

The five risks the proposal names, plus five it does not, each with its measurement consequence.

| Threat | Mechanism | Measurement consequence | Mitigation |
|---|---|---|---|
| **Precision collapse** *(proposal risk 1)* | Every expert selects `int8` | V2 fails by construction; the pool budget rises to 80 units | `L_budget`; temperature schedule; report the budget, not just perplexity |
| **Expert collapse** *(proposal risk 2)* | The router uses one expert | v2 degenerates to a single-expert model | `L_bal`, unchanged from v1; `frac_e` telemetry |
| **Gradient starvation** *(proposal risk 3)* | Experts receive no gradient | Weak representations; a negative result for the wrong reason | Stage-1 exploration (decision D7); per-expert gradient norms |
| **Soft-to-hard gap** *(proposal risk 4)* | Soft-phase quality does not survive hard selection | **A positive v2 result that is an artifact** | The §16.8 protocol; report B/C, never A |
| **Fake-quantization illusion** *(proposal risk 5)* | Claiming memory savings while master weights are FP32 | The headline claim is unsupported | §8.1 gating; state that neither fake quant nor the soft mixture saves memory |
| **Budget-reading ambiguity** *(new)* | `u_e` per-slot vs pool differ by ~60x | `L_budget` values are incomparable across runs | Decision D5 recorded in the manifest |
| **Router-change confound** *(new)* | E1 changes the router, the INT8 operator, and the z-loss at once | E1 vs Baseline measures three things; the whole matrix becomes uninterpretable | Decisions D4 and `lambda_z`; enumerate every adjacent-row difference |
| **Token-budget mismatch** *(new)* | v2's 10K steps is 8.2% of the v1 budget | Baseline and v2 are not comparable at all | [Document 03 §14.3](03-training-pipeline.md); match budgets or label explicitly |
| **Ternary/int2 storage identity** *(new)* | Both pack to 2 bits | A byte-only report cannot distinguish the learned allocation | §16.2; report by name per expert |
| **Precision-LR saturation** *(new)* | `lr = 5e-3` x 5,000 steps saturates the softmax | Silent collapse early in Stage 3 | Log `H_e` from the first step of Stage 3; tune LR and temperature together |
| **Missing INT8 baseline** *(new)* | The stated success test references a run that does not exist | The headline criterion cannot be evaluated | §16.9; add the run or restate the criterion |

---

## 17. Checklist

Items marked **[v2]** apply to the proposed MoMQGE-LP evaluation only. The v1 Baseline MUST satisfy the
unmarked items and MUST NOT be modified to satisfy the **[v2]** ones.

**Pre-registration (before any primary run)**

- [ ] All metrics, test sets, decoding settings, and extraction rules fixed and written down.
- [ ] The success criterion of §9 recorded verbatim, including the definition of "materially worsens."
- [ ] Pilot runs completed: exact-task difficulty calibrated so baselines land in the 20–80% range.
- [ ] Tokenizer pre-flight tests T1–T8 passed ([Document 02 §13](02-tokenization-and-embeddings.md#13-recommendation-for-the-starter-prototype)).
- [ ] Token provenance labels built into the dataset artifact so conditional routing shares are
      computable.
- [ ] Accounting convention chosen (physical INT2 recommended) and applied to all variants.

**General quality**

- [ ] `L_val` computed on the full validation set, teacher-forced, FP32-accumulated CE.
- [ ] The MoE balance loss **excluded** from `L_val`.
- [ ] Perplexity and **bits-per-byte** both reported.
- [ ] Individual seed values shown, not only means.
- [ ] Validation curves reported; best-vs-final choice pre-registered.
- [ ] No comparison to published perplexities from different tokenizers.

**Exact tasks**

- [ ] ≥ 1,000 test instances per stratum; binomial CIs reported.
- [ ] L1 / L2 / L3 splits computed and reported separately.
- [ ] Stratified tables by digit count and carry count.
- [ ] Leakage checks passed (instance hashes disjoint; tokenizer corpus disjoint).
- [ ] Greedy decoding, no penalties, `max_new_tokens` documented.
- [ ] Raw generations retained for audit.
- [ ] Extraction rule applied identically to all variants.
- [ ] Context-limit and max-length truncations flagged, not silently scored as failures.

**Routing**

- [ ] `share_precise(step)` trace from step 0, for every variant and seed.
- [ ] Specialization index `S` computed per layer, per seed, with spread.
- [ ] Router entropy conditioned on token class.
- [ ] Co-selection matrices by token class.
- [ ] **Starvation/overload check performed before any H1 verdict is stated.**
- [ ] Both sequence-level and token-level provenance definitions computed.

**Memory and performance**

- [ ] All five memory quantities of §7.1 reported, each labelled with its convention.
- [ ] Full component breakdown including the expert share of total (~32% at starter scale).
- [ ] Measured parameter count replaces the "~20M" estimate.
- [ ] Scale/metadata overhead included in serialized bytes.
- [ ] INT2 packing alignment verified for the actual tensor shapes.
- [ ] **No latency, throughput, or deployed-memory number reported from the fake-quant implementation.**
- [ ] Byte-traffic arithmetic reported as arithmetic, labelled as not a performance measurement.

**Statistics**

- [ ] ≥ 3 seeds per variant (5 recommended); the same seed set across variants.
- [ ] Paired analysis by seed; McNemar for instance-level exact-match comparisons.
- [ ] Effect sizes reported alongside or instead of p-values at `n = 3`.
- [ ] Multiplicity correction for the C-vs-A and C-vs-B comparisons.
- [ ] Exploratory analyses labelled as such.

**Reporting**

- [ ] The results document follows the §15 template.
- [ ] H1, H2, and H3 evaluated as separate claims.
- [ ] The §9.4 decision-table cell identified explicitly.
- [ ] Limitations stated, including the capability floor and scale-transfer bounds.
- [ ] The statement that no standard capability benchmark is usable at this scale is included (§11.2).

**v2 learnable-precision evaluation [v2]**

- [ ] **[v2]** Precision distribution reported **by name, per expert, per layer**, plus the full
      `P(b|e)` vector — not only the argmax, and never only a byte total.
- [ ] **[v2]** Precision entropy logged **from the first step of Stage 3** and plotted over training.
- [ ] **[v2]** Precision entropy (`ln 4 = 1.386`) and router entropy (`ln 10 = 2.303`) plotted on
      **separate axes**, never compared numerically.
- [ ] **[v2]** Step-0 router entropy logged for both Baseline and E1; the MLP router does not start
      near-uniform.
- [ ] **[v2]** Joint utilization-and-precision table reported (§16.5), including the traffic-weighted
      mean precision, which is not the unweighted pool average.
- [ ] **[v2]** The router row in §7.2's breakdown table updated for v2: `0.800 MB` vs v1's `0.020 MB`.
- [ ] **[v2]** Precision-controller parameters (`40`, `160 B`) present in the accounting.
- [ ] **[v2]** Expert bytes reported for the actual learned allocation, with soft-phase vs
      hard-selected stated.
- [ ] **[v2]** Every budget number states its cost vector (theoretical or physical), its `u_e` reading,
      its `B_target`, and its units.
- [ ] **[v2]** The final pool budget compared against the Baseline's `28.68` / `32`. A v2 run above
      the Baseline's budget is not a precision-reduction result.
- [ ] **[v2]** The §16.8 three-evaluation protocol run: A (soft), B (hard), C (hard + fine-tune), with
      `gap` and `recovery` both reported.
- [ ] **[v2]** **B or C reported as the model's quality — never A.**
- [ ] **[v2]** The §16.9 "INT8 Baseline" gap resolved before runs: either an all-INT8 reference run is
      added and labelled not-budget-matched, or the criterion is restated against the v1 Baseline.
- [ ] **[v2]** V1, V2, and V3 each evaluated with their numbers, and the verdict stated.
- [ ] **[v2]** All eleven §16.10 threats checked, with which applied and how.
- [ ] **[v2]** It is stated plainly that neither fake quantization nor the soft mixture yields any
      memory or speed benefit.
- [ ] **[v2]** Tokens/sec and peak VRAM labelled as **training-time** quantities, not inference
      measurements.
