# MoMQGE Documentation Set

Companion documentation for the **MoMQGE** (*Mixture of Mixed-Quantized Gated Experts*) research
design: a mixed-precision Mixture-of-Experts language model in which a small pool of INT8 routed
experts coexists with a larger pool of ternary (1.58-bit) routed experts under a single global FP16
top-2 router.

Source documents this set explains:

| File | Role |
|---|---|
| [`mixed_precision_moe_design.md`](../mixed_precision_moe_design.md) | Working design notes / spec |
| `MoMQGE_scientific_paper.pdf` / `.docx` | Research design manuscript (architecture + experimental protocol) |

> **Status caveat, carried through every page in this set.** MoMQGE is a *proposed* architecture and
> evaluation protocol. No benchmark numbers are claimed anywhere in the manuscript, and none are
> claimed here. Wherever a document discusses expected behaviour, it is framed as a hypothesis to be
> tested, not a result. Any statement of the form "X improves Y" is a *pre-registered prediction*
> that requires multi-seed controlled experiments to support.

---

## 1. What this documentation set is for

The manuscript specifies *what* MoMQGE is. This documentation set explains *how every component of
an LLM implementation of that shape works*, from the ground up: attention arithmetic, tokenizer
choices, the training loop, quantization mechanics, routing, decoding, distributed execution, and
evaluation. It is written for three audiences at once:

- **Beginners** — each document starts with intuition and plain-language definitions before any math.
- **Implementers** — each document contains the exact shapes, orderings, dtype contracts, and
  numerical invariants needed to build the reference implementation.
- **Reviewers / experimenters** — each document flags the design decisions that are *hypotheses*,
  the ablations that isolate them, and the threats to validity.

Progression within each document is deliberately **beginner → intermediate → advanced**:

```
Section 1-2   Intuition and vocabulary, no formulas
Section 3-5   Precise math, shapes, and data flow
Section 6-8   Numerical analysis, failure modes, edge cases
Section 9+    MoMQGE-specific decisions, open questions, checklist
```

## 2. Document index

| # | Document | Covers |
|---|---|---|
| 00 | [README](README.md) *(this file)* | Orientation, conventions, spec cross-reference |
| 01 | [Architecture Overview](01-architecture-overview.md) | Transformer block, RMSNorm, residual stream, multi-head self-attention, causal masking, RoPE vs learned absolute positions, SwiGLU feed-forward, pre-norm vs post-norm, parameter counting |
| 02 | [Tokenization & Embeddings](02-tokenization-and-embeddings.md) | BPE, WordPiece, SentencePiece/Unigram, byte-level vs BPE, vocabulary sizing trade-offs, embedding tables, weight tying vs untied heads, INT8 embedding fake-quantization, positional encoding interaction |
| 03 | [Training Pipeline](03-training-pipeline.md) | Corpus preparation, tokenization and packing, sequence construction, batching, causal LM objective, cross-entropy from logits, label smoothing, AdamW, warmup + cosine schedule, gradient clipping, QAT master-weight loop, checkpointing, logging |
| 04 | [Mixed Precision & Quantization](04-mixed-precision-and-quantization.md) | FP32/TF32/FP16/BF16/FP8 formats and their exponent/mantissa budgets, dynamic loss scaling, autocast policy, quantization fundamentals (scale/zero-point, symmetric vs asymmetric, per-tensor vs per-channel vs per-token), fake quantization, straight-through estimator, ternary abs-mean quantizer, INT8 weight+activation quantizers, bit accounting (1.585 vs INT2 packing) |
| 05 | [Mixture of Experts](05-mixture-of-experts.md) | Conditional computation, dense-vs-sparse FFN, router architectures, softmax + top-k selection, gate renormalization, load-balancing auxiliary loss, capacity factors and token dropping, expert collapse, dispatch strategies (loop / gather / grouped GEMM / all-to-all), precise-group starvation |
| 06 | [Inference & Decoding](06-inference-and-decoding.md) | Prefill vs decode, the autoregressive loop, KV-cache layout and sizing, cache arithmetic for MoMQGE's shape, greedy / temperature / top-k / top-p / min-p / repetition penalty, beam search, speculative decoding, stopping criteria, batched serving and continuous batching |
| 07 | [Scaling & Parallelism](07-scaling-and-parallelism.md) | Memory model of training (params, grads, optimizer states, activations), data parallelism, ZeRO/FSDP stages, tensor parallelism, pipeline parallelism and bubbles, **expert parallelism** and all-to-all cost, sequence/context parallelism, 3D/4D composition, communication volume, scaling laws and the MoMQGE scale-up path |
| 08 | [Evaluation](08-evaluation.md) | Validation loss and perplexity (and its pitfalls), exact-match evaluation for arithmetic and code, held-out template construction and leakage control, routing telemetry, memory accounting protocol, latency/throughput measurement, benchmark suites, human evaluation, safety and refusal metrics, the pre-registered success criterion |
| 09 | [Glossary & References](09-glossary-and-references.md) | Alphabetical terminology, symbol table, notation conventions, cited related work |

### Suggested reading orders

- **New to LLMs:** 01 → 02 → 03 → 04 → 05 → 06 → 08 → 07.
- **Implementing MoMQGE now:** 00 → 04 → 05 → 01 → 03 → 08, then 06 and 07 when scaling.
- **Reviewing the science:** 05 → 08 → 04 (bit-accounting sections) → 07 (systems threats).

## 3. The MoMQGE reference configuration

Every document refers back to this single configuration. It is reproduced from Appendix A of the
manuscript so that numbers in the docs can be checked against the spec without opening the PDF.

```yaml
model:
  n_layers: 4
  d_model: 256
  n_heads: 4            # head_dim = d_model / n_heads = 64
  d_ff: 512             # SwiGLU hidden width, identical for both expert groups
  vocab_size: 16000     # placeholder inside the specified 8k-32k range
  context_length: 256
moe:
  precise_experts: 2          # INT8 weights
  precise_weight_bits: 8
  ternary_experts: 8          # weights in {-1, 0, +1}
  ternary_values: [-1, 0, 1]
  ternary_nominal_bits: 1.585 # information-theoretic: log2(3)
  ternary_packed_bits: 2      # physical fixed-width INT2 storage
  top_k: 2                    # global over all 10 experts
  router_precision: fp16
  aggregation_precision: fp16
quantization:
  weight_int8: symmetric_per_output_channel
  activation_int8: symmetric_per_token
  ternary_scale: absmean
  training_mode: fake_quant_ste
training:
  optimizer: AdamW
  master_weight_dtype: fp32
  aux_loss_coefficient: 0.01
  schedule: warmup_then_cosine
  random_seeds: 3
```

### Precision map (the core of the design)

```
                token ids
                   |
        +----------v-----------+
        | Token embedding      |  INT8 fake-quant, per-row scale, UNTIED from head
        +----------+-----------+
                   |
   repeat n_layers = 4 times:
                   |
        +----------v-----------+
        | RMSNorm              |  high precision (FP16/FP32)
        | Q,K,V,O projections  |  INT8 fake-quant, per-output-channel weights
        | attention scores     |  FP16/FP32  <-- never quantized
        | softmax              |  FP16/FP32  <-- never quantized
        +----------+-----------+
                   |  residual add (FP16 stream)
        +----------v-----------+
        | RMSNorm              |  high precision
        | Router (1 linear)    |  FP16, scores ALL 10 experts
        | top-2 select         |  global across both precision groups
        |        |             |
        |   +----+----+        |
        |   v         v        |
        | INT8      ternary    |  2 experts     8 experts
        | SwiGLU    SwiGLU     |  identical topology, identical d_ff = 512
        |   +----+----+        |
        |        v             |
        | gate renormalize     |  FP16
        | weighted aggregate   |  FP16 accumulation (FP32 as ablation only)
        +----------+-----------+
                   |  residual add (FP16 stream)
                   v
        +----------------------+
        | final RMSNorm        |
        | LM head              |  FP16, untied
        +----------------------+
                   |
                logits -> cross-entropy (FP32 reduction)
```

## 4. Conventions used throughout

### Shapes

Tensors are written `[dim0, dim1, ...]` with symbolic names, not raw numbers, unless a concrete
example helps. Standard symbols:

| Symbol | Meaning | Starter value |
|---|---|---|
| `B` | batch size (sequences) | TBD |
| `T` | sequence length | 256 (context length) |
| `N = B*T` | flattened token count | — |
| `L` | number of Transformer layers | 4 |
| `d` | `d_model`, residual-stream width | 256 |
| `h` | number of attention heads | 4 |
| `dh` | head dimension `d/h` | 64 |
| `df` | expert SwiGLU hidden width | 512 |
| `E` | experts per layer | 10 (2 precise + 8 ternary) |
| `k` | experts activated per token | 2 |
| `V` | vocabulary size | 16000 |

### Dtype names

`fp32` / `fp16` / `bf16` / `fp8` follow IEEE and vendor conventions described in
[Document 04](04-mixed-precision-and-quantization.md). `int8` means signed 8-bit integer in
`[-127, 127]` for weights (symmetric) and `[-128, 127]` for activations, as specified in §5.2 of
the manuscript. `ternary` means the symbol set `{-1, 0, +1}` multiplied by a single abs-mean scale.

### Bit accounting — the two conventions

The manuscript insists on separating these, and so do these docs. **Never mix them in one number.**

1. **Theoretical / information-rate accounting.** A ternary symbol carries `log2(3) ≈ 1.585` bits.
   MoMQGE's per-layer expert budget under this convention is `2*8 + 8*1.585 = 28.68` bit-units per
   weight element. Comparable all-ternary inventory: ≈18 experts. Comparable all-4-bit: ≈7 experts.
2. **Physical / packed accounting.** A common fixed-width container stores each ternary symbol in
   **2 bits** (INT2). Under this convention the budget is `2*8 + 8*2 = 32` units, matched by **16**
   all-ternary experts or **8** all-4-bit experts.

Real reported memory must additionally include scales, zero-points, padding, alignment, and
serialization metadata. See [Document 04 §9](04-mixed-precision-and-quantization.md) and
[Document 08 §7](08-evaluation.md) for the disclosure protocol.

### Fake quantization ≠ compression

The reference implementation uses **fake quantization with a straight-through estimator**: the
forward pass consumes quantized-then-dequantized values, while FP32 latent master weights receive
gradients. This measures *quality under quantization*. It does **not** reduce resident memory and
does **not** accelerate matrix multiplication, because the latent FP32 parameters stay resident and
quantized values are reconstructed each forward pass. Any latency or memory claim requires a real
packed representation plus kernels that consume it. This distinction is repeated wherever it matters.

### Normative language

- **MUST / MUST NOT** — a requirement of the reference design or of the evaluation protocol.
- **SHOULD** — strongly recommended; deviations must be recorded in the run config.
- **MAY** — an ablation or implementation freedom.
- **HYPOTHESIS** — an unverified prediction. Must be labelled as such in any report.

## 5. Cross-reference map: manuscript section → documentation

| Manuscript section | Primary document | Supporting documents |
|---|---|---|
| §1 Introduction, RQ1–RQ4, H1–H3 | 08 (success criterion) | 05, 04 |
| §2 Related Work | 09 (references) | 05 (MoTE/MxMoE contrast) |
| §3 Problem Formulation, bit budget | 04 §9 | 08 §7 |
| §4 Architecture, §4.1 block, §4.2 expert topology, §4.3 scale | 01 | 05 §3 |
| §5 Quantization and Numerical Design | 04 | 03 §7 (QAT loop) |
| §6 Router, Dispatch, Objective; §6.1 load balancing | 05 | 08 §5 (routing metrics) |
| §7 Training Methodology | 03 | 04 §4 (autocast/loss scaling) |
| §8 Experimental Design and Evaluation | 08 | 04 §9, 07 §8 |
| §9 Ablation Plan | 08 §9 | 05 §10, 04 §10 |
| §10 Implementation and Systems | 05 §8 (dispatch), 07 | 06 (inference) |
| §11 Risks and Threats to Validity | 08 §10 | every document's failure-mode section |
| Appendix A Reference Configuration | 00 §3 | all |
| Appendix B Minimum Implementation Checks | 03 §10, 04 §11, 05 §11 | 08 §11 |

## 6. Open decisions that must be fixed before the first controlled run

These are listed in the manuscript as unresolved. They are tracked here so the docs stay honest
about what is *not* yet specified.

| Decision | Options | Affects | Where discussed |
|---|---|---|---|
| Tokenizer | Byte-level BPE vs SentencePiece unigram; vocab 8k–32k | Embedding/head size, arithmetic token granularity, exact-task measurability | 02 §6, §8 |
| Corpus | TinyStories vs WikiText-103 | General-loss baseline, scale of achievable quality | 03 §2 |
| Exact-task mixture | Digit-addition templates, code snippets; ratio to general corpus | Whether RQ1 is measurable at all | 03 §3, 08 §3 |
| Initialization | Scratch vs up-cycle a dense checkpoint | Must be held fixed across variants | 03 §8 |
| Positional encoding | RoPE vs learned absolute (spec is silent) | Length extrapolation, attention numerics | 01 §6 |
| Batch size / token budget | Unspecified | Reproducibility, convergence | 03 §4, §6 |
| Learning rate | Must be **swept per precision variant** | Ternary training may need a different regime | 03 §6, 04 §7 |
| Hardware + kernel maturity | CPU/GPU, fake-quant vs packed kernels | Whether RQ4 is answerable | 07 §9, 08 §8 |

## 7. How to keep these docs correct

- Any change to `mixed_precision_moe_design.md` MUST be reflected here in the same commit.
- Numbers in these docs must be *derivable*, not asserted. Show the arithmetic.
- Do not add benchmark results to these documents. Results belong in a separate results report that
  states seeds, hardware, accounting convention, and whether kernels were real or fake-quant.
- Each document ends with a checklist; keep checklists aligned with Appendix B of the manuscript.
