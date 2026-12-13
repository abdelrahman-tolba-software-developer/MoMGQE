# 02 — Tokenization & Embeddings

How text becomes integers, how integers become vectors, and why the tokenizer choice is a
**first-order architectural decision** for MoMGQE rather than a preprocessing detail.

**Prerequisites:** [Document 01 §1](01-architecture-overview.md#1-what-a-language-model-actually-computes).
**Related:** [01 §9.1](01-architecture-overview.md#91-why-the-lm-head-is-untied) (untied head),
[04 §6](04-mixed-precision-and-quantization.md) (INT8 embedding quantization),
[08 §3](08-evaluation.md) (exact-task evaluation, which the tokenizer can silently break).

---

## Table of contents

1. [Why tokenize at all](#1-why-tokenize-at-all)
2. [The tokenization design space](#2-the-tokenization-design-space)
3. [Byte-Pair Encoding (BPE)](#3-byte-pair-encoding-bpe)
4. [WordPiece and Unigram LM tokenizers](#4-wordpiece-and-unigram-lm-tokenizers)
5. [SentencePiece: the wrapper, not the algorithm](#5-sentencepiece-the-wrapper-not-the-algorithm)
6. [Tokenizer properties that matter for MoMGQE](#6-tokenizer-properties-that-matter-for-momgqe)
7. [Vocabulary sizing: the arithmetic](#7-vocabulary-sizing-the-arithmetic)
8. [Embedding layers](#8-embedding-layers)
9. [INT8 embedding quantization in MoMGQE](#9-int8-embedding-quantization-in-momgqe)
10. [The output head and weight tying](#10-the-output-head-and-weight-tying)
11. [Special tokens, BOS/EOS, and chat templates](#11-special-tokens-boseos-and-chat-templates)
12. [Failure modes](#12-failure-modes)
13. [Recommendation for the starter prototype](#13-recommendation-for-the-starter-prototype)
14. [Checklist](#14-checklist)

---

## 1. Why tokenize at all

### 1.1 Beginner framing

Neural networks do arithmetic on numbers. Text is a sequence of characters. Something must convert
one into the other, and the conversion determines three things at once:

1. **What the model's atomic units are.** Is "unbelievable" one thing, or three (`un`, `believ`,
   `able`)? Is "1234" one thing, or four digits?
2. **How long sequences get.** Fewer tokens per sentence means less quadratic attention cost and
   more content per 256-token window.
3. **What the model can represent exactly.** If digits are merged into multi-digit tokens, the model
   never sees individual digits and cannot easily learn place-value arithmetic.

Point 3 is why tokenization is load-bearing for MoMGQE specifically. The entire hypothesis H1 is
about **exact-task accuracy on multi-digit addition**. Whether that task is even *learnable* depends
on how numbers are tokenized. Section 6 develops this.

### 1.2 The three historical strategies

| Strategy | Unit | Vocabulary | Problems |
|---|---|---|---|
| **Word-level** | Whole whitespace-delimited words | Huge (100k–1M+) or truncated | Out-of-vocabulary (OOV) words become `<unk>`; rare words get no training signal; morphology explodes the vocab |
| **Character-level** | Single characters | Tiny (~100–300) | Sequences become 5–10x longer; each token carries almost no semantic content; attention budget wasted on spelling |
| **Subword** | Frequent morphemes / word pieces | Moderate (8k–128k) | Balances both: no OOV in principle, compact sequences, meaningful units |

**Every modern LLM uses subword tokenization.** MoMGQE's specified 8k–32k vocabulary range places it
firmly in subword territory.

### 1.3 Byte-level: the OOV escape hatch

A subword tokenizer whose base alphabet is the 256 byte values can encode *any* input, including
emoji, arbitrary Unicode, and binary garbage, with no `<unk>` token at all. This is the difference
between:

- **Byte-level BPE** (GPT-2/3/4 style): base vocab = 256 bytes, merges operate on byte sequences.
  Never fails.
- **Character/Unicode-level BPE**: base vocab = observed characters. Can hit unseen characters.

For a research prototype that will be fed *synthetic code snippets and arithmetic strings*, byte-level
is the safer choice: it guarantees no OOV surprises on unusual characters.

---

## 2. The tokenization design space

Four largely independent axes. Understanding them separately prevents conflating "which algorithm"
with "which vocabulary size."

```
Axis 1: BASE UNITS        bytes  |  unicode chars  |  words
Axis 2: MERGE ALGORITHM   BPE (frequency)  |  Unigram LM (likelihood)  |  WordPiece (likelihood)
Axis 3: VOCAB SIZE        8k ... 32k ... 128k ... 500k
Axis 4: NORMALIZATION     none | NFKC | lowercase | whitespace-collapse | digitsplit
```

Axis 4 is the most overlooked and the most consequential for MoMGQE. **Normalization happens before
merging**, so it determines what merges are even possible. A tokenizer that lowercases cannot
distinguish "US" from "us". A tokenizer that applies NFKC will convert `½` to `1⁄2` and full-width
digits to ASCII digits.

---

## 3. Byte-Pair Encoding (BPE)

### 3.1 The algorithm

BPE is a **greedy, frequency-driven, bottom-up merge** procedure. It starts from the base alphabet
and repeatedly merges the most frequent adjacent pair until the vocabulary reaches the target size.

```
INITIALIZE
   vocab  <- all base units (e.g. 256 bytes) + special tokens
   corpus <- training text split into base units, grouped by word with counts

REPEAT until |vocab| == target_size:
   1. Count every adjacent pair (a, b) across all words, weighted by word frequency
   2. Select the pair with the highest count; ties broken deterministically
   3. Add the concatenation a+b to vocab
   4. Record the merge rule (a, b) -> ab in the ordered merge list
   5. Apply the merge throughout the corpus

OUTPUT
   vocab      : symbol -> id
   merges.txt : ordered list of merge rules (order matters at encode time)
```

### 3.2 A worked example

Suppose the training corpus (word: count) is:

```
low    : 5      lower  : 2      newest : 6      widest : 3
```

Split into characters with a word-boundary marker `</w>` (BPE convention):

```
l o w </w>            x5
l o w e r </w>        x2
n e w e s t </w>      x6
w i d e s t </w>      x3
```

Pair counts, iteration 1:

| Pair | Count | Source |
|---|---|---|
| `e s` | 9 | newest(6) + widest(3) |
| `s t` | 9 | newest(6) + widest(3) |
| `l o` | 7 | low(5) + lower(2) |
| `o w` | 7 | low(5) + lower(2) |
| `e r` | 2 | lower |
| `w </w>` | 5 | low |
| ... | | |

Highest is `e s` (or `s t`, tie — broken deterministically, say lexicographically). Merge `e s` →
`es`. Iteration 2 now sees `es t` with count 9, merges to `est`. Iteration 3 sees `l o` with count 7,
merges to `lo`. And so on.

The resulting vocabulary contains frequent subwords like `est`, `lo`, `low`, `er` — morphemes emerge
*without any linguistic knowledge being supplied*. That is BPE's appeal: it is unsupervised and
corpus-adaptive.

### 3.3 Encoding with a trained BPE model

Encoding is **not** simply "apply merges in order to the string." The correct procedure, per word:

```
1. Split the word into base units
2. Repeat:
     find the pair in the current split that appears EARLIEST in merges.txt
     if none found, stop
     merge that pair
3. Map resulting symbols to ids; unknown symbols indicate a bug (byte-level: impossible)
```

The "earliest in the merge list" rule — not "most frequent in this word" — is what makes encoding
deterministic and consistent with training. A common implementation bug is to use rank ordering
incorrectly, producing tokenizations that differ from training time.

### 3.4 Properties

| Property | BPE |
|---|---|
| Objective | Maximize pair frequency (a heuristic, not a likelihood) |
| Determinism | Yes, given a fixed merge list |
| Suboptimality | Greedy merges are locally optimal, globally arbitrary |
| Robustness | Byte-level base → no OOV ever |
| Training cost | Linear-ish in corpus size with a good implementation; can be slow in naive Python |

---

## 4. WordPiece and Unigram LM tokenizers

### 4.1 Unigram LM (the SentencePiece default)

Runs BPE **backwards**. Instead of merging up, it starts with a large candidate vocabulary and
**prunes down** to the target size, keeping the symbols whose removal would least reduce corpus
likelihood.

The model assumes each token is emitted independently with probability `p_i`:

```
P(x) = sum over all valid segmentations S of x:   prod over tokens t in S:  p(t)
```

The most likely segmentation is found by **Viterbi dynamic programming** in `O(n * max_token_len)`
time:

```
best[0] = 0
for i in 1..n:
    best[i] = max over j < i, and over tokens t matching x[j:i]:
                  best[j] + log p(t)
```

Pruning loop:

```
1. Initialize vocab large (e.g. all substrings above a frequency threshold)
2. Fit p(t) by EM to maximize corpus likelihood
3. For each candidate symbol, compute the loss increase if it were removed
4. Remove the symbols with smallest loss increase, keeping (1 - pruning_ratio) of them
5. Repeat 2-4 until |vocab| == target
```

**Key difference from BPE:** because the model is probabilistic, encoding can be **stochastic** —
sample a segmentation proportional to `P(x)` instead of taking the argmax. This is *subword
regularization*, a data-augmentation technique that improves robustness. BPE has no equivalent.

### 4.2 WordPiece

BERT's tokenizer. Similar to Unigram in that it scores merges by likelihood, but the merge criterion
is the **likelihood gain of the merge itself**:

```
score(a, b) = count(ab) / ( count(a) * count(b) )
```

This differs from BPE's `count(ab)`: WordPiece favors merging pairs that are *surprisingly* frequent
together relative to their individual frequencies, which normalizes against very common single
characters. WordPiece also uses the `##` prefix to mark non-initial subwords (`play`, `##ing`).

### 4.3 Comparison

| Criterion | BPE | Unigram LM | WordPiece |
|---|---|---|---|
| Direction | Bottom-up merge | Top-down prune | Bottom-up merge |
| Selection metric | Pair frequency | Corpus log-likelihood | Likelihood ratio |
| Probabilistic model | No | Yes | Yes |
| Stochastic encoding | No | Yes (subword regularization) | No |
| Viterbi decoding | No | Yes | Yes |
| Typical users | GPT family, most modern LLMs | SentencePiece/ALBERT/T5 | BERT family |
| Implementation complexity | Low | Medium–high (EM + Viterbi) | Medium |

For a from-scratch research prototype, **byte-level BPE is the pragmatic default**: simplest to
train, simplest to reason about, best-understood failure modes, and matches the tokenizer family most
LLM checkpoints use (relevant if MoMGQE later up-cycles a dense teacher, per manuscript §7.3).

---

## 5. SentencePiece: the wrapper, not the algorithm

A frequent confusion. **SentencePiece is a library**, not a tokenization algorithm. It provides:

1. **Language-independent preprocessing.** It treats the input as a raw Unicode stream and handles
   the space character *as a token*, using a printable substitute (`▁`, U+2581) rather than
   whitespace-splitting. This makes the tokenizer **fully reversible** — detokenization is exact
   string reconstruction, with no language-specific detokenization rules.

   ```
   BPE (whitespace-split):    "hello world" -> ["hello", "world"]      -> loses the space position
   SentencePiece:             "hello world" -> ["▁hello", "▁world"]    -> exact round-trip
   ```

2. **Both algorithms.** You choose `--model_type=bpe` or `--model_type=unigram`.

3. **Embeddability.** The trained model is a single self-contained protobuf file, loadable without
   the original training corpus. This matters enormously for reproducibility — a MoMGQE run config
   can reference one file hash and be exactly reproducible.

Why the space-as-token design matters for exact tasks: it means leading whitespace is *explicit* in
the token stream. For code generation, indentation is semantic. A whitespace-splitting tokenizer
discards or normalizes it; SentencePiece preserves it.

---

## 6. Tokenizer properties that matter for MoMGQE

This is the most important section of this document. The manuscript specifies an exact-task mixture
of **multi-digit addition** and **simple code examples** (§7.2), and evaluates by **exact match**
(§8.2). Both are tokenizer-sensitive.

### 6.1 Number tokenization — the arithmetic killer

Most mainstream BPE tokenizers trained on web text merge frequent digit sequences into single tokens:

```
GPT-2 style:      "1234"  ->  ["12", "34"]        or even ["1234"] for common numbers
GPT-4 / Llama:    "1234"  ->  ["1", "234"]        varies
```

Consequences for multi-digit addition:

| Tokenization of `1234 + 5678` | Effect on learnability |
|---|---|
| Digit-level `["1","2","3","4","+","5","6","7","8"]` | Place-value alignment is visible; carry propagation is a local operation the model can learn; **9 tokens** |
| Chunked `["12","34","+","56","78"]` | The model must internally decompose chunks back into digits and learn addition tables for 2-digit numbers (100x100 = 10,000 combinations); **5 tokens** |
| Whole-number `["1234","+","5678"]` | Each number is an opaque symbol; addition requires memorizing every pair; effectively unlearnable beyond training distribution; **3 tokens** |

**A chunked number tokenizer can make RQ1 unanswerable.** If the model cannot represent individual
digits, no amount of INT8 expert capacity will produce exact-match addition — and the experiment
will measure tokenizer inadequacy rather than precision allocation.

This is a genuine confound that the manuscript does not currently address. It must be resolved
before the first run.

### 6.2 Options and their costs

| Option | How | Cost |
|---|---|---|
| **Force digit splitting** | Pre-tokenization regex that inserts boundaries between every digit | Adds tokens (sequence length grows for number-heavy text); diverges from the base tokenizer's natural distribution |
| **Choose a digit-splitting tokenizer** | Some modern tokenizers split digits by default | Constrains tokenizer choice |
| **Add digit tokens to the vocab explicitly** | Reserve 10 ids for `0`–`9` and ensure they exist as single symbols | Cheap and clean; must still ensure the *encoder* picks them |
| **Accept chunking and change the task** | Use tasks that are not digit-wise (e.g. comparison, copying) | Weakens the exact-task hypothesis |

The recommended approach for a controlled experiment: **digit-splitting normalization plus explicit
single-digit tokens in the vocabulary**, applied identically to training and evaluation data, and
documented in the run config. Then verify with a round-trip test that `"1234"` encodes to exactly
four tokens.

### 6.3 Code tokenization

Code has structure that natural-language tokenizers handle poorly:

| Code feature | Tokenizer concern |
|---|---|
| Indentation | Must be preserved exactly. SentencePiece `▁` handles this; whitespace-collapse normalization destroys it |
| Camel/snake_case identifiers | BPE often splits these usefully (`getUserName` → `get`,`User`,`Name`) but not reliably |
| Punctuation density | `{}()[];:.,` are frequent and each needs a stable single token |
| Rare Unicode in strings | Byte-level base prevents OOV |
| Newlines | Must be a distinct token, not absorbed into adjacent whitespace |

For "simple code examples" at prototype scale, a byte-level tokenizer is adequate. What matters more
is that the **evaluation rubric is fixed before runs** (manuscript §8.2) — whether code is scored by
exact string match or by execution pass. Exact string match on code is brittle: two functionally
identical solutions differ by whitespace. See [Document 08 §4](08-evaluation.md).

### 6.4 Vocabulary coverage of the exact-task mixture

A tokenizer trained *only* on TinyStories or WikiText-103 will have merges optimized for English
prose. Adding synthetic arithmetic and code to the **training data** without including similar text
in the **tokenizer training corpus** means those patterns tokenize inefficiently — more tokens per
example, longer sequences, less content per 256-token context window.

Recommendation: include a small sample of the exact-task generator output in the tokenizer training
corpus, but **keep tokenizer training data and evaluation data disjoint**. Leakage through the
tokenizer is subtle and easy to miss: if the exact evaluation instances were in the tokenizer corpus,
their digit sequences may have become single tokens, and the model may effectively have seen them.

### 6.5 Sequence length inflation

The starter context is `T = 256`. Digit splitting inflates number-heavy sequences by roughly 2–4x
compared to chunked tokenization. A 20-digit addition problem that occupies 8 tokens under chunking
occupies ~22 under digit splitting, plus the surrounding template text.

Check: **does a full exact-task example fit in 256 tokens with the chosen tokenizer?** If not, the
model never sees the complete problem and answer in one context window, and exact-match accuracy is
bounded by truncation rather than by precision. This is a hard prerequisite for the experiment.

---

## 7. Vocabulary sizing: the arithmetic

The spec allows `V ∈ [8k, 32k]` with 16k as a placeholder. Here is what the choice actually costs,
using the parameter derivation from [Document 01 §10](01-architecture-overview.md#10-parameter-counting-for-the-starter-configuration).

### 7.1 Memory and parameter impact

With `d = 256` and an **untied** head, the vocabulary contributes `2 * V * d` parameters:

| `V` | Embedding params | Head params | Total vocab params | % of ~25M model | Serialized (INT8 emb + FP16 head) |
|---|---|---|---|---|---|
| 8,000 | 2.048M | 2.048M | 4.096M | 20% | 2.05 MB + 4.10 MB = **6.14 MB** |
| 16,000 | 4.096M | 4.096M | 8.192M | 33% | 4.10 MB + 8.19 MB = **12.29 MB** |
| 32,000 | 8.192M | 8.192M | 16.384M | 50% | 8.19 MB + 16.38 MB = **24.58 MB** |

Compare with the **entire expert pool**: `10 experts * 393,216 params * 4 layers = 15.73M` logical
parameters, whose *quantized* serialized cost is roughly:

```
precise (INT8, 1 byte/param) : 2 * 393,216 * 4 = 3.15 MB
ternary (INT2, 0.25 byte/param): 8 * 393,216 * 4 = 3.15 MB
scales (FP32)                : negligible (~41 KB)
-------------------------------------------------------
total expert pool            ≈ 6.34 MB
```

**The vocabulary at `V = 16k` costs nearly twice the entire expert pool.** At `V = 32k` it costs
four times as much.

### 7.2 Why this threatens the experimental design

Variants A, B, and C are matched on **expert memory budget**. But if non-expert memory (embedding +
head + attention) is 2–4x the expert memory, then:

- The "matched memory" claim covers a minority of the model's footprint.
- Differences in expert precision are diluted in any *total-model* memory comparison.
- A reviewer can fairly object that the experiment optimizes a small slice of the budget.

Mitigations, all of which must be reported:

1. **Report expert memory and total memory separately**, with the exact breakdown.
2. **Use the smallest vocabulary that does not cripple the exact tasks.** `V = 8k` halves the
   non-expert overhead versus 16k. A byte-level BPE at 8k still covers ASCII fully and handles
   digits and code punctuation.
3. **Hold `V` identical across all variants** — non-negotiable, or the comparison is confounded.
4. Consider **tying the embedding and head** if the precision conflict can be resolved (e.g. accept
   an FP16 embedding for all variants). This halves vocab memory but changes the spec. It would be
   an architectural deviation to justify explicitly.

### 7.3 Vocabulary size vs sequence length

Larger vocabularies compress text more, reducing tokens-per-document:

```
typical English: bytes per token ≈ 3.5 - 4.5  (small vocab)  down to  5 - 7  (128k vocab)
```

At `T = 256`, a larger vocabulary means more *content* per training sequence, which improves data
efficiency. But at prototype scale with a small corpus, the larger embedding table has more
parameters to fit per unit of training data — and each rare token's embedding is updated rarely, so
it stays near its random initialization.

**Rule of thumb:** vocabulary size should scale with corpus size. For TinyStories (~2M tokens after
dedup) or a subset of WikiText-103, `V = 8k` is defensible and `V = 32k` is likely over-parameterized
— most embeddings would be undertrained.

---

## 8. Embedding layers

### 8.1 What an embedding table is

A matrix `Emb ∈ R^{V x d}`. Token id `i` selects row `i`:

```
x_t = Emb[token_t]
```

This is a **gather**, not a matmul — no arithmetic happens, just memory reads. Equivalent to a
one-hot vector times the matrix, but implemented as an index lookup for efficiency:

```
one-hot [V] @ Emb [V, d]  ==  Emb[i]        but costs V*d FLOPs vs d memory reads
```

### 8.2 Gradient sparsity

Only the rows corresponding to tokens present in the batch receive gradients. In a batch of `N = B*T`
tokens, at most `min(N, V)` distinct rows are updated. At prototype scale with `N` possibly smaller
than `V`, a large fraction of the embedding table receives **no gradient at all in a given step**.

Consequences:

- Rare-token embeddings train slowly and stay near initialization.
- Sparse gradient updates interact badly with **Adam**'s momentum: the standard dense
  implementation keeps momentum for rows that were not updated, effectively decaying them. Most
  frameworks handle this correctly for `nn.Embedding` (sparse gradients), but it is worth verifying.
- With **weight decay** in AdamW, decay is applied to all parameters regardless of whether they
  received a gradient. For embeddings this shrinks rare-token rows toward zero every step even when
  unused. Common practice: **exclude embeddings from weight decay.**

### 8.3 Initialization scale

Embeddings are typically initialized with a smaller standard deviation than interior weights, often
`std = 0.02` or `1/sqrt(d)`. The reason: the embedding output flows directly into the residual
stream, and pre-norm architectures accumulate magnitude with depth. Starting the stream at a
controlled scale keeps the first RMSNorm meaningful.

For MoMGQE, an additional consideration: the **INT8 per-row quantizer** computes `s_row = max(|Emb_row|) / 127`.
If a row is initialized with an extreme outlier, that row's scale inflates and all other entries in
the row lose resolution. A heavy-tailed initialization (e.g. Student-t) would be a poor choice here.
Gaussian or truncated-Gaussian initialization keeps per-row max values predictable.

### 8.4 Embedding dimension vs vocabulary

`d = 256` is small. There is a known interaction: with a large vocabulary and small `d`, distinct
token embeddings must be packed into a low-dimensional space, increasing cosine similarity between
unrelated tokens. At `V = 16k`, `d = 256`, the table has 4.1M parameters in a 256-dimensional space
— 16,000 vectors in 256 dimensions is not geometrically crowded, so this is fine. At `V = 32k` it is
still fine. This is not a constraint at starter scale, but it becomes one if `V` grows without `d`.

---

## 9. INT8 embedding quantization in MoMGQE

The spec (§4 table, §5.2) states: *"Token embedding — INT8 weights; per-row fake quantization at
lookup; embedding is not tied to the output head."*

### 9.1 Per-row symmetric quantization

Each vocabulary entry `i` is a vector of `d = 256` values, quantized with its **own** scale:

```
for each row i in [0, V):
    s_i   = max_j |Emb[i, j]| / 127
    q_ij  = clip( round( Emb[i,j] / s_i ), -127, 127 )
    Emb_hat[i, j] = s_i * q_ij          # dequantized value used in the forward pass
```

Storage: `V * d` INT8 values plus `V` FP32 scales.

```
V = 8,000 :  8,000 * 256 * 1 byte + 8,000 * 4 bytes = 2.048 MB + 32 KB  = 2.08 MB
V = 16,000: 16,000 * 256 * 1 byte + 16,000 * 4 bytes = 4.096 MB + 64 KB  = 4.16 MB
V = 32,000: 32,000 * 256 * 1 byte + 32,000 * 4 bytes = 8.192 MB + 128 KB = 8.32 MB
```

versus FP16 at `V = 16k`: `16,000 * 256 * 2 = 8.19 MB`. So INT8 halves the embedding, saving ~4 MB —
comparable to the entire ternary expert pool. That is a real saving at this scale.

### 9.2 Why per-row rather than per-tensor

A single global scale across the whole `V x d` table would be set by the largest-magnitude entry
anywhere in the table. Rows whose entries are all small would then use only a few of the 255
available levels — severe resolution loss. Per-row scaling gives each token the full INT8 range.

The cost is `V` extra FP32 scalars (64 KB at `V = 16k`), which is 1.6% overhead. Worth it.

### 9.3 "Fake quantization at lookup"

The phrase is precise. Two implementation strategies exist:

| Strategy | What happens | Cost |
|---|---|---|
| **Quantize the whole table each forward** | Compute `Emb_hat` for all `V` rows, then gather | `O(V * d)` work per step, most of it wasted — only `N` rows are used |
| **Quantize at lookup** | Gather the FP32 rows first, then apply the quantizer to the gathered `[N, d]` tensor | `O(N * d)` work |

The spec says **"at lookup"**, which means the second. This is important for prototype speed: with
`V = 16k` and `N = B*T` possibly a few thousand, quantizing on demand is 5–10x cheaper.

Correctness note: per-row scales must still be computed from the **full row** of the latent FP32
weight, not from the gathered subset — but since gathering takes whole rows, the gathered row *is*
the full row. So the scale is correct either way. What must NOT happen is computing a scale over the
`[N, d]` gathered batch as a whole (that would be per-tensor over the batch, a different and wrong
quantizer).

### 9.4 STE through the embedding

The backward pass uses the straight-through estimator: gradients flow to the latent FP32 `Emb`
unchanged, as if the quantizer were the identity. Full treatment in
[Document 04 §5](04-mixed-precision-and-quantization.md).

One subtlety specific to embeddings: because gradients are **sparse** (only gathered rows), the STE
must not densify them. If the framework materializes a dense `[V, d]` gradient, memory grows by
`V * d * 4` bytes per step and the optimizer slows dramatically. Verify that the quantizer preserves
sparse gradient structure, or accept dense gradients knowingly at prototype scale.

### 9.5 Invariant to test

After every quantizer call, verify the dequantized embedding satisfies the INT8 contract:

- `Emb_hat[i, j] / s_i` is an integer in `[-127, 127]` for all `i, j`.
- `max_j |Emb_hat[i,j]| ≈ 127 * s_i` (the row's max magnitude uses the full range).
- No row has `s_i = 0` (an all-zero embedding row would make the scale degenerate; guard with
  `s_i = max(max|row|, eps) / 127`).

---

## 10. The output head and weight tying

### 10.1 What the head does

A single linear projection from the residual stream to vocabulary logits:

```
logits = RMSNorm(h_final) @ W_head^T        W_head ∈ R^{V x d}
         [B, T, 256]      [256, V]   ->     [B, T, V]
```

At `V = 16k`, `d = 256`, this produces a `[B, T, 16000]` tensor — **by far the largest activation in
the model**. For `B = 8`, `T = 256`, that is `8 * 256 * 16000 * 2 bytes (FP16) = 65.5 MB` per layer
of logits, materialized once. Memory-efficient implementations chunk the loss computation over the
sequence dimension to avoid holding all logits at once.

### 10.2 Weight tying

Sharing `W_head = Emb` is common in LLMs. Rationale: both map between token identity and semantic
space, so the learned representation is arguably the same object. Saves `V * d` parameters — at
`V = 32k`, `d = 256`, that is 8.2M parameters, a third of MoMGQE's total.

Arguments **against** tying, in general:

- Input and output roles differ: the embedding must make *similar-meaning tokens close*, while the
  head must make *the correct next token score highest given context*. These are related but not
  identical objectives.
- Tying couples the gradient signals, which can slow convergence for the head.
- Empirically, at large scale, untied heads often win slightly; at small scale with limited data,
  tying acts as a regularizer and often wins.

### 10.3 Why MoMGQE cannot tie

The decisive reason is precision, and it is structural rather than empirical:

```
embedding : INT8 fake-quant, per-row symmetric scales
LM head   : FP16, no quantization
```

A tied matrix would need one representation. The options and their costs:

| Resolution | Consequence |
|---|---|
| Quantize the head to INT8 | Logits are computed from quantized weights across a 16k-way softmax. Small logit perturbations change the argmax and thus the sampled token. Highest-risk component to quantize, and the manuscript deliberately keeps it FP16 |
| Keep the embedding FP16 | Forfeits ~4 MB of savings — comparable to the whole ternary pool. Undercuts the memory motivation |
| Keep two copies (untied) | Costs `V * d` extra parameters but preserves both precision assignments |

MoMGQE chooses the third. **This is a defensible design decision and should be defended explicitly in
the paper**, because a reviewer will notice the parameter cost. The defence: the precision map is the
contribution, and tying would break it.

### 10.4 The confound to control

Untied heads mean MoMGQE's non-expert memory is larger than a tied equivalent. Since baselines A and
B share the same embedding/head structure, the *comparison* is fair as long as **all three variants
make the identical tying decision and use the identical `V`**. If variant A used a tied head and
variant C did not, the memory matching would be invalid. Add this to the variant-construction
checklist.

### 10.5 Head precision and logit scale

An FP16 head producing FP16 logits over `V = 16k` classes: the cross-entropy reduction should
accumulate in **FP32** ([Document 01 §11.2](01-architecture-overview.md#112-cross-entropy)). Softmax
over 16k FP16 logits without FP32 accumulation loses measurable precision, particularly early in
training when logits are near-uniform and the loss is `log(V) ≈ 9.68`.

---

## 11. Special tokens, BOS/EOS, and chat templates

### 11.1 The standard set

| Token | Purpose | MoMGQE relevance |
|---|---|---|
| `<pad>` | Fill short sequences to a common length | Only needed if not packing sequences; id usually 0 |
| `<bos>` | Begin of sequence | Signals the model to start generating |
| `<eos>` | End of sequence | The stopping criterion for generation ([Document 06 §8](06-inference-and-decoding.md)) |
| `<unk>` | Unknown symbol | **Should not exist** in a byte-level tokenizer |
| `<|task|>` markers | Delimit task types in a mixed corpus | Optional; see below |

These occupy reserved ids and are **never produced by the merge algorithm** — they are added to the
vocabulary explicitly and excluded from tokenization of raw text.

### 11.2 Should MoMGQE use explicit task markers?

The exact-task mixture contains general language, arithmetic, and code. A tempting design is to
prefix each example with a task token:

```
<arith> 1234 + 5678 = 6912 <eos>
<code>  def add(a, b): return a + b <eos>
<text>  the cat sat on the mat <eos>
```

**This is a design decision with a real effect on RQ2.** The manuscript asks:

> RQ2: Can a global router learn to allocate exact or syntax-sensitive token patterns to the precise
> group **without explicit task labels or hard-coded token rules**?

Adding a `<arith>` task marker provides exactly the "explicit task label" that RQ2 says should not be
needed. It would make routing specialization trivially learnable — the router could key on one token
— and would therefore **not answer RQ2**. It would answer a different, weaker question.

Recommendation: **no task markers in the baseline.** If the experiment shows no specialization, a
task-marker variant becomes a *diagnostic ablation* that separates "the router cannot learn this"
from "the router can learn this but the signal is too weak." That is a genuinely informative
ablation, but it belongs in §9 of the manuscript's ablation table, not the baseline.

Even without task markers, format differences exist implicitly: arithmetic examples have distinctive
surface forms (`digits`, `+`, `=`, digits) that the router can in principle detect. Whether it does
is the empirical question.

### 11.3 EOS and sequence packing

If sequences are packed to fill 256 tokens with no padding
([Document 03 §3](03-training-pipeline.md)), `<eos>` must appear between documents so the model
learns where one ends. Without it, the model never learns to stop generating, and evaluation by
exact match becomes unreliable because output boundaries are ambiguous.

Whether attention should cross `<eos>` boundaries within a packed sequence is a real choice:

| Choice | Effect |
|---|---|
| Full attention across the pack | Simpler; small cross-document contamination; standard in much pretraining |
| Block-diagonal attention within the pack | Clean document separation; requires a per-segment mask; slightly more complex kernel |

For a prototype with `T = 256`, full attention is acceptable and standard. Record the choice.

---

## 12. Failure modes

| Failure | Symptom | Diagnosis | Fix |
|---|---|---|---|
| Numbers tokenized as chunks | Arithmetic exact-match near 0 for all variants; no separation between A/B/C | Print `tokenize("1234 + 5678")`; count tokens | Digit-splitting normalization (§6.2) |
| Exact-task example exceeds context | Truncation warnings; loss computed on partial examples | Measure token length distribution of generated examples | Shorter numbers, or larger `T`, or fewer examples per sequence |
| Tokenizer trained on eval data | Suspiciously good exact-match; rare tokens absent | Check whether eval instances appear in tokenizer corpus | Disjoint corpora (§6.4) |
| Non-reversible detokenization | Generated text has mangled whitespace | Round-trip test: `detok(tok(s)) == s` | Use SentencePiece or verify the detokenizer |
| Encoding differs train vs eval | Loss curve fine but generation poor | Compare `merges.txt` rank handling; hash the tokenizer file | Single tokenizer artifact, hash-pinned in config |
| Embedding rows with zero scale | NaN in quantized embedding | Assert `s_i > 0`; check for dead rows | `s_i = max(max\|row\|, eps)/127` |
| Dense gradients through embedding | Optimizer step time explodes; memory spikes | Profile gradient density | Preserve sparse gradients through the STE |
| Weight decay shrinking rare embeddings | Rare-token norms decay to ~0 over training | Log per-row embedding norms | Exclude embeddings from weight decay |
| Vocab mismatch across variants | Memory comparison invalid | Compare tokenizer hashes across A/B/C runs | Enforce in the run harness |

---

## 13. Recommendation for the starter prototype

A concrete, defensible configuration. These are **recommendations**, not spec changes — any deviation
must be recorded in the run config and applied identically to variants A, B, and C.

| Decision | Recommendation | Justification |
|---|---|---|
| Algorithm | Byte-level BPE | Simplest to train and verify; no OOV; matches the family most up-cycling teachers use |
| Library | SentencePiece with `--model_type=bpe` | Self-contained artifact, exact reversibility, hash-pinnable for reproducibility |
| Base units | 256 bytes | Guarantees coverage of code and arbitrary Unicode |
| Vocabulary size | **8,000** | Halves non-expert memory vs 16k (§7.1); adequate for TinyStories/WikiText-scale corpus; leaves headroom for reserved digit tokens |
| Normalization | NFKC off; whitespace preserved; **digits force-split** | Preserves code indentation (§6.3); makes arithmetic representable (§6.1) |
| Reserved tokens | `<pad>`, `<bos>`, `<eos>`; explicit `0`–`9` single-digit symbols | Digit tokens guaranteed present and single-symbol |
| Task markers | **None** | Required by RQ2's "without explicit task labels" (§11.2) |
| Weight tying | **Untied**, per spec | Precision conflict is structural (§10.3) |
| Embedding init | Truncated normal, `std = 0.02` | Keeps per-row max values predictable for the INT8 scale (§8.3) |
| Embedding quantization | Per-row symmetric INT8, fake-quant at lookup, STE backward | Per spec §5.2 |
| Weight decay on embeddings | **Excluded** | Sparse updates make decay harmful (§8.2) |
| Verification | Round-trip test + digit-count test + context-fit test, run at dataset build time | Catches §12 failures before training starts |

### Required pre-flight tests

Before any training run, assert all of the following. These are cheap and each one has caught a real
class of bug.

```
T1  detokenize(tokenize(s)) == s                     for 1000 random corpus strings
T2  len(tokenize("1234 + 5678 = 6912"))              == expected digit-split count
T3  every digit character maps to exactly one token id, and that id decodes to that digit
T4  max token length over 10,000 exact-task examples  <  256
T5  <eos> appears exactly once per example and is the final token
T6  tokenizer artifact hash recorded in the run config
T7  no eval-set string appears in the tokenizer training corpus
T8  vocab size == 8000 and ids 0..255 are the byte tokens
```

---

## 14. Checklist

- [ ] Tokenizer algorithm, library, and version recorded; artifact hash pinned in the run config.
- [ ] Byte-level base alphabet; `<unk>` not required and not present.
- [ ] Vocabulary size chosen and justified against the memory arithmetic in §7.1.
- [ ] **Digits are force-split into single-character tokens**; verified by test T2/T3.
- [ ] Exact-task examples fit inside the 256-token context; verified by test T4.
- [ ] Tokenization is exactly reversible; verified by test T1.
- [ ] Tokenizer training corpus is disjoint from evaluation data; verified by test T7.
- [ ] The **same** tokenizer and vocabulary are used by variants A, B, and C.
- [ ] No task-type markers in the baseline (RQ2 requires learning without explicit labels).
- [ ] `<bos>` / `<eos>` / `<pad>` reserved and never emitted by merges.
- [ ] Embedding table INT8 fake-quantized **per row**, symmetric, quantized **at lookup**.
- [ ] Per-row scale guarded: `s_i = max(max|row|, eps) / 127`; no zero scales.
- [ ] Dequantized embedding satisfies the INT8 invariant (§9.5).
- [ ] Embedding gradients remain sparse through the STE.
- [ ] Embeddings excluded from weight decay.
- [ ] LM head FP16 and **untied**; tying decision identical across variants.
- [ ] Cross-entropy over `V` logits accumulates in FP32.
- [ ] Logit tensor memory accounted for; loss chunked over sequence if needed.
- [ ] Tokenizer-driven sequence-length inflation reported alongside the context length.
