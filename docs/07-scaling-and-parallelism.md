# 07 — Scaling & Parallelism

The memory model of training, the four axes of parallelism, how they compose, and what MoMQGE's
mixed-precision MoE structure changes about each. Ends with the concrete scale-up path from the
4-layer prototype.

**Prerequisites:** [Document 01 §10](01-architecture-overview.md#10-parameter-counting-for-the-starter-configuration),
[Document 04 §3.2](04-mixed-precision-and-quantization.md#32-memory-accounting-for-mixed-precision-training).
**Related:** [05 §8.5](05-mixture-of-experts.md#85-strategy-4-all-to-all-for-expert-parallelism) for
dispatch; [08 §8](08-evaluation.md) for the systems measurements this enables.

---

## Table of contents

1. [Why parallelism exists](#1-why-parallelism-exists)
2. [The memory model of training](#2-the-memory-model-of-training)
3. [Data parallelism](#3-data-parallelism)
4. [ZeRO and FSDP: sharded data parallelism](#4-zero-and-fsdp-sharded-data-parallelism)
5. [Tensor parallelism](#5-tensor-parallelism)
6. [Pipeline parallelism](#6-pipeline-parallelism)
7. [Expert parallelism — the MoE axis](#7-expert-parallelism--the-moe-axis)
8. [Sequence and context parallelism](#8-sequence-and-context-parallelism)
9. [Composing the axes: 3D and 4D parallelism](#9-composing-the-axes-3d-and-4d-parallelism)
10. [Communication analysis](#10-communication-analysis)
11. [Scaling laws and MoE](#11-scaling-laws-and-moe)
12. [MoMQGE at starter scale: what is actually needed](#12-momqge-at-starter-scale-what-is-actually-needed)
13. [The MoMQGE scale-up path](#13-the-momqge-scale-up-path)
14. [How quantization changes the parallelism calculus](#14-how-quantization-changes-the-parallelism-calculus)
15. [Failure modes](#15-failure-modes)
16. [Checklist](#16-checklist)

---

## 1. Why parallelism exists

Three distinct pressures, each solved by a different technique. Conflating them is the most common
source of confusion in this area.

| Pressure | Symptom | Solution family |
|---|---|---|
| **Too much data** — training would take too long on one device | Utilization is fine, wall-clock is not | Data parallelism |
| **Model too big** — parameters, gradients, and optimizer states exceed device memory | OOM before the first step | ZeRO/FSDP, tensor parallelism, pipeline parallelism |
| **Activations too big** — a single sequence's intermediate tensors exceed memory | OOM during forward, usually at long context | Activation checkpointing, sequence parallelism |

A fourth, MoE-specific pressure:

| Pressure | Symptom | Solution |
|---|---|---|
| **Expert pool too big** — the routed parameters dominate memory and are only sparsely used | OOM from expert weights; poor utilization | Expert parallelism |

MoMQGE's premise attacks the fourth pressure by a different route: **make the experts cheap** rather
than distributing them. Ternary experts are 4x smaller than INT8 and 8x smaller than FP16, so the pool
that would need expert parallelism at FP16 may fit on one device at ternary. That is a real
architectural answer to a systems problem, and it is worth naming as such.

---

## 2. The memory model of training

### 2.1 The four consumers

For a model with `P` parameters trained with AdamW in mixed precision:

```
1. PARAMETERS
   FP32 master weights        : 4 P bytes
   FP16 forward copy          : 2 P bytes        (optional; some implementations cast on the fly)

2. GRADIENTS
   FP16 gradients             : 2 P bytes

3. OPTIMIZER STATES  (Adam)
   FP32 momentum  m           : 4 P bytes
   FP32 variance  v           : 4 P bytes

4. ACTIVATIONS
   per layer, per token       : depends on d, T, B, and whether checkpointing is used
```

Items 1–3 are **model states** — they scale with `P` and are independent of batch size. Item 4 scales
with `B * T * L` and is what limits the micro-batch.

### 2.2 The standard 16-bytes-per-parameter figure

```
4 (master) + 2 (grad) + 4 (m) + 4 (v) = 14 bytes   with on-the-fly FP16 casting
4 (master) + 2 (fp16 copy) + 2 (grad) + 4 (m) + 4 (v) = 16 bytes   with a stored copy
```

The commonly cited "16 bytes per parameter" assumes the stored FP16 copy.

### 2.3 MoMQGE's QAT memory

The quantization-aware training loop adds a wrinkle: **quantized values are derived, not stored as
master copies**, but the latent FP32 weights are still the optimization target
([Document 04 §7](04-mixed-precision-and-quantization.md#7-fake-quantization-and-the-straight-through-estimator)).

```
per parameter:
   FP32 latent master weight   : 4 bytes     <- required, the optimizer target
   FP16 forward copy           : 0 bytes     <- fake-quant derives the forward value on the fly
   FP16 gradient               : 2 bytes
   FP32 Adam m                 : 4 bytes
   FP32 Adam v                 : 4 bytes
   ------------------------------------------------
                                 14 bytes
```

So MoMQGE's QAT state is **14 bytes per parameter — the same as ordinary mixed-precision training.**
Quantization saves nothing here. This is the concrete form of the manuscript's insistence that fake
quantization provides no memory benefit (§5, §10).

### 2.4 Worked example: the starter configuration

From [Document 01 §10.5](01-architecture-overview.md#105-grand-total), `P ≈ 25.0M` at `V = 16k`.

```
model states : 25.0e6 * 14 bytes = 350 MB
```

Activations, roughly, for `B = 32`, `T = 256`, `d = 256`, `L = 4`, `d_ff = 512`, FP16:

```
per layer:
   residual stream         : B*T*d*2          = 32*256*256*2    =  4.2 MB
   attention Q,K,V         : 3 * B*T*d*2      =                12.6 MB
   attention scores        : B*h*T*T*2        = 32*4*256*256*2  = 16.8 MB
   attention output        : B*T*d*2          =                 4.2 MB
   router logits + probs   : B*T*E*2 * 2      = 32*256*10*2*2   =  0.3 MB
   expert inputs (gathered): B*T*k*d*2        = 32*256*2*256*2  =  8.4 MB
   SwiGLU intermediates    : B*T*k*d_ff*2 * 2 = 32*256*2*512*2*2= 33.6 MB
   expert outputs          : B*T*k*d*2        =                 8.4 MB
   ------------------------------------------------------------------
   per layer total                                                 ~88 MB

x 4 layers  =  ~354 MB   (without activation checkpointing)
```

The **logits** are the single largest activation and are easy to forget:

```
logits : B*T*V*2 = 32*256*16000*2 = 262 MB       <- materialized once, at the head
```

Total: `350 MB (states) + 354 MB (activations) + 262 MB (logits) ≈ 966 MB`.

**The entire starter configuration trains in under 1 GB.** It fits on any GPU made in the last decade,
and comfortably on a laptop. At `V = 8k` the logits halve and the total drops to ~830 MB.

### 2.5 The conclusion that follows

> **No parallelism is required for the MoMQGE prototype.** Not data parallelism for memory reasons,
> not ZeRO, not tensor parallelism, not pipeline parallelism, not expert parallelism.

Data parallelism may still be wanted for **throughput** — running 3 variants × 3 seeds × an LR sweep is
40+ runs ([Document 03 §12.3](03-training-pipeline.md#123-run-matrix)), and running them in parallel
across devices is a practical speedup. But that is embarrassingly parallel at the *run* level, not at
the *model* level, and requires no distributed-training machinery at all.

Everything else in this document is therefore about **the scale-up path**, not the prototype. It is
included because the manuscript's §11 lists "scale-transfer risk" as a threat, and reasoning about that
risk requires knowing what scaling would actually involve.

---

## 3. Data parallelism

### 3.1 The mechanism

Replicate the full model on `D` devices. Split each global batch into `D` micro-batches. Each device
computes forward, backward, and its local gradients. Then **all-reduce** the gradients so every device
has the mean, and each applies the identical optimizer step.

```
device 0: batch_0 -> grad_0 -\
device 1: batch_1 -> grad_1 --+--> all-reduce (sum or mean) --> identical grad on all devices
device 2: batch_2 -> grad_2 --/                                      |
device 3: batch_3 -> grad_3 -/                                       v
                                                          identical optimizer step
                                                          -> weights stay in sync
```

Because every device starts with identical weights and applies identical updates, they remain
bit-identical (modulo reduction-order nondeterminism in the all-reduce).

### 3.2 What it does and does not solve

| | |
|---|---|
| **Solves** | Throughput. Near-linear speedup with `D` up to communication limits |
| **Does not solve** | Model size. Every device holds the full `14 P` bytes of model states |

### 3.3 Ring all-reduce

The standard implementation. With `D` devices and a gradient tensor of `M` bytes, ring all-reduce
performs `2(D-1)/D * M` bytes of transfer per device — **independent of `D`** in the limit. This is why
data parallelism scales well: communication cost per device does not grow with device count.

```
phase 1 (reduce-scatter): D-1 steps, each sending M/D bytes -> every device holds one reduced shard
phase 2 (all-gather)    : D-1 steps, each sending M/D bytes -> every device holds the full result
```

### 3.4 Gradient accumulation with data parallelism

The global batch is `D * micro_batch * accumulation_steps`. All-reduce happens **once per optimizer
step**, at the end of accumulation — not per micro-batch. Doing it per micro-batch multiplies
communication by the accumulation factor for no benefit.

### 3.5 MoE-specific data-parallelism issue

With data parallelism and an MoE layer, each device sees a different micro-batch and therefore computes
**different routing decisions**. Two consequences:

1. **The load-balancing loss is computed on local statistics.** `frac_e` on device 0 differs from
   device 1. The gradient all-reduce averages them, which is approximately correct but not identical to
   computing the balance loss over the global batch. At `D = 1` (MoMQGE's case) this is moot.

2. **Expert utilization is uneven across devices.** Even with a globally balanced router, a given
   micro-batch may route heavily to a subset of experts. This creates **straggler devices** — one
   device runs 5 experts while another runs 2, and the all-reduce waits for the slowest. This is a real
   performance problem in MoE data parallelism at scale, and one motivation for expert parallelism
   (§7), which makes expert load a communication problem rather than a compute-imbalance problem.

For MoMQGE's reference loop implementation (§8.2 of Document 05), expert execution is a Python loop,
so imbalance shows up as variable loop iterations rather than as a kernel-level straggler. Still worth
logging per-device expert utilization if `D > 1`.

### 3.6 Determinism

All-reduce reduction order depends on the ring topology and is not guaranteed stable across runs or
configurations. FP addition is not associative, so results differ in the last bits. For MoMQGE's
3-seed protocol this is acceptable — the seeds already produce different results by design. It does
mean **bit-exact reproduction across different device counts is impossible**, which should be stated
rather than discovered.

---

## 4. ZeRO and FSDP: sharded data parallelism

### 4.1 The observation

In ordinary data parallelism, every device holds an **identical full copy** of parameters, gradients,
and optimizer states. That is `D`-fold redundancy. ZeRO (Zero Redundancy Optimizer) removes it by
**sharding** those states across devices and gathering them on demand.

### 4.2 The three stages

```
stage 1 : shard OPTIMIZER STATES only           m, v      -> P/D per device
stage 2 : shard optimizer states + GRADIENTS    m, v, g   -> P/D per device
stage 3 : shard all + PARAMETERS                w, m, v, g -> P/D per device   (= FSDP)
```

| Stage | Model-state memory per device | Communication vs plain DP | Notes |
|---|---|---|---|
| 0 (plain DP) | `14 P` | `1x` (one all-reduce) | Baseline |
| 1 | `4P + 2P + 8P/D` | `1x` | Free win at large `D`; optimizer states dominate |
| 2 | `4P + 10P/D` | `1x` | Still ~1x communication |
| 3 (FSDP) | `14P/D` | **`1.5x`** | Full sharding; extra all-gather for parameters |

Stage 3 is what PyTorch calls **FSDP** (Fully Sharded Data Parallel).

### 4.3 Why stage 3 costs 1.5x communication

Plain DP: one all-reduce of gradients = `2M` bytes per device (reduce-scatter + all-gather).

FSDP stage 3 per layer:
```
forward  : all-gather parameters        (M/D per device, M total)
backward : all-gather parameters again  (M total)   <- needed because they were freed
backward : reduce-scatter gradients     (M total)
                                     ---------------
                                       3M vs plain DP's 2M  =  1.5x
```

The extra all-gather is the price of not keeping parameters resident. It can be avoided by trading
memory back (keeping parameters gathered), which is the usual tuning knob.

### 4.4 Interaction with quantization-aware training

This is where MoMQGE's design creates a genuine complication.

FSDP shards the **FP32 latent master weights**. But MoMQGE's quantizers operate on the **full weight
tensor**:

| Quantizer | Granularity | Shardable? |
|---|---|---|
| INT8 per-output-channel | One scale per **row** of `W` | **Yes**, if sharding is along rows — each shard holds complete rows and can compute its own scales |
| Ternary abs-mean | One scale for the **whole tensor** (`mean(\|W\|)`) | **No, not locally** — computing `mean(\|W\|)` requires a reduction across all shards |
| Per-token activation | One scale per activation row | Yes — activations are not sharded by FSDP |

**The ternary scale is the problem.** Under FSDP stage 3, each device holds `1/E` of the ternary
weight tensor. To compute `alpha = mean(|W|)` it must reduce across all shards — an extra collective
**inside every forward pass, for every ternary expert, in every layer**.

With 8 ternary experts × 3 tensors × 4 layers = **96 extra all-reduces per forward pass**. That is
prohibitively expensive.

Options:

| Option | Cost | Correctness |
|---|---|---|
| All-gather the full ternary weight before quantizing | Same as FSDP's parameter all-gather; the quantizer runs on the gathered tensor | Correct, and this is what a standard FSDP implementation does anyway for the forward pass — the quantizer simply runs after the gather |
| Per-shard abs-mean scales | No extra communication | **Changes the quantizer.** Each shard gets its own scale, so the effective representation is no longer per-tensor. A deviation from the spec |
| Cached scale from the previous step | No communication | Stale by one step; probably fine in practice but is an approximation to disclose |
| Do not use FSDP stage 3 | No complication | **The right answer for MoMQGE** (§12) |

The first option is what actually happens in practice: FSDP all-gathers parameters for the forward pass
regardless, and the fake quantizer runs on the gathered tensor. So the complication is smaller than it
first appears — **but the all-gather defeats the memory saving for the quantized forward pass**, since
the full FP32 weight is momentarily resident. Under fake quantization there was no memory saving
anyway (§2.3), so nothing is lost. Under a real packed deployment the analysis would be different and
would need redoing.

### 4.5 Activation checkpointing

Not a ZeRO stage, but the standard companion technique. Instead of storing all intermediate
activations, store only layer inputs and **recompute** the rest during backward:

```
memory : activations drop from O(L) to O(sqrt(L)) or O(1) per layer
compute: ~33% more FLOPs (one extra forward pass)
```

For MoMQGE's starter configuration, activations are ~354 MB (§2.4) — checkpointing is unnecessary. It
becomes relevant when `d`, `T`, or `L` grows.

An MoE-specific subtlety: recomputing the forward pass during backward **re-runs the router**, and the
routing decisions must be identical. With deterministic top-k they are. But if any nondeterminism
enters (e.g. a nondeterministic scatter), the recomputed routing could differ from the original,
producing silently wrong gradients. Pin the routing decisions or verify determinism.

---

## 5. Tensor parallelism

### 5.1 The mechanism

Split individual weight matrices across devices so that a **single layer's** computation is
distributed. Each device holds a shard of every weight and computes a partial result; collectives
combine them.

### 5.2 Attention: shard by head

Multi-head attention splits naturally along the head dimension
([Document 01 §5.2](01-architecture-overview.md#52-shapes-and-mechanics)):

```
TP degree = t,  n_heads = h,  requires h divisible by t

device i holds:  W_q[:, i*h/t : (i+1)*h/t]     (and same for W_k, W_v)
                 W_o[i*h/t : (i+1)*h/t, :]

compute: each device runs its own heads entirely locally, producing a partial [B,T,d] output
combine: ALL-REDUCE over the W_o partial sums
```

Because heads are independent, there is **no communication inside the attention computation** — only
one all-reduce at the end. This is why attention tensor-parallelizes so cleanly.

For MoMQGE with `h = 4`: TP degrees 2 and 4 are possible. TP > 4 would require splitting individual
heads, which is much less clean.

### 5.3 MLP / expert: shard by hidden dimension

The standard Megatron-style split for a two-projection FFN:

```
FFN(x) = W_2 * GELU(W_1 x)

device i holds:  W_1[i*d_ff/t : (i+1)*d_ff/t, :]     (row shard)
                 W_2[:, i*d_ff/t : (i+1)*d_ff/t]     (column shard)

compute:  each device computes its slice of the intermediate [B,T,d_ff/t] and applies GELU locally
          then multiplies by its W_2 shard -> a PARTIAL [B,T,d] output
combine:  ALL-REDUCE over the partial sums
```

One all-reduce per FFN. The intermediate never needs to be gathered — that is the elegance of the
row-then-column arrangement.

### 5.4 SwiGLU under tensor parallelism

MoMQGE's experts use **three** projections ([Document 01 §8.2](01-architecture-overview.md#82-gated-linear-units-and-swiglu)):

```
Expert(x) = W_down ( SiLU(W_gate x) ⊗ (W_up x) )
```

`W_gate` and `W_up` are both `[d, d_ff]` and are **sharded identically along `d_ff`**. The elementwise
product then happens locally on each device's `[B, T, d_ff/t]` slice, and `W_down` is sharded along its
input dimension. Same single all-reduce at the end.

```
device i:
    gate_i = x @ W_gate_i     [B,T,d_ff/t]
    up_i   = x @ W_up_i       [B,T,d_ff/t]
    h_i    = SiLU(gate_i) ⊗ up_i      <- local, no communication
    out_i  = h_i @ W_down_i            [B,T,d]  partial
combine:  all-reduce(out_i)
```

Clean. The `d_ff = 512` expert hidden width supports TP degrees 2, 4, 8 (giving per-device widths of
256, 128, 64). Below ~64 the per-device matmul becomes too small to be efficient.

### 5.5 The MoE complication: expert tensor parallelism

Applying TP to an MoE layer means each expert's weights are sharded across devices. This works, but:

| Issue | Detail |
|---|---|
| **All-reduce count** | One per MoE layer, same as a dense FFN. Fine |
| **Routing replication** | Every device must compute the same routing decision, since each holds a shard of *every* expert. The router is replicated and its output identical everywhere — no communication needed, but the computation is redundant |
| **Ragged batches** | Each device processes the same token set (all tokens, since all experts are present as shards), so no ragged-batch problem. Better than expert parallelism in this respect |
| **Quantization scale locality** | INT8 per-output-channel scales: `W_gate` is sharded along `d_ff` (its output dim), so each device holds complete scale groups. **Works.** Ternary per-tensor abs-mean: the tensor is split, so `mean(\|W\|)` needs a cross-device reduction. **Same problem as FSDP (§4.4)** |
| **Memory** | Each device holds `1/t` of every expert. The full expert pool is still `E * expert_size`, sharded |

The ternary scale issue recurs. Under TP, computing the abs-mean scale of a sharded ternary tensor
requires an all-reduce of `sum(|W|)` and `count`. That is **one small scalar all-reduce per ternary
tensor per forward pass** — 96 of them for MoMQGE. Cheap in bytes (each is a single float), but 96
collective launches per forward pass is significant latency at small scale.

Mitigations: fuse the scale reductions across all ternary tensors in a layer into one collective, or
use per-shard scales and disclose the deviation.

### 5.6 Tensor parallelism limits

TP communicates **twice per Transformer layer** (once after attention, once after the FFN/MoE), and
the communication is on the critical path — nothing can proceed until the all-reduce completes. This
makes TP very sensitive to interconnect bandwidth:

| Interconnect | Practical TP limit |
|---|---|
| NVLink within a node (~600 GB/s) | TP up to 8 |
| PCIe within a node (~64 GB/s) | TP 2, painfully |
| Ethernet/InfiniBand across nodes | **TP across nodes is almost never done** |

Rule of thumb: **TP degree ≤ GPUs per node**, and usually TP = 2, 4, or 8.

For MoMQGE, `h = 4` and `d_ff = 512` cap useful TP at 4 regardless of interconnect.

---

## 6. Pipeline parallelism

### 6.1 The mechanism

Split the model **by layer**. Device `i` holds layers `[i*L/t, (i+1)*L/t)`. Activations flow forward
through the devices; gradients flow back.

```
device 0 : layers 0-15      device 1 : layers 16-31     device 2 : layers 32-47     device 3 : layers 48-63
     |                          ^                            ^                           ^
     +--- activations --------->+--- activations ----------->+--- activations ---------->+
     +<-- gradients ------------+<-- gradients --------------+<-- gradients -------------+
```

Communication volume is small — only the activation tensor `[B, T, d]` crosses each boundary, once per
micro-batch. Much cheaper than TP. The problem is **the bubble**.

### 6.2 The bubble

With one micro-batch, only one device works at a time:

```
time ->
device 0: [F][                ][B][            ]
device 1:    [   idle   ][F][         ][B][  idle  ]
device 2:                [ idle ][F][    ][B][ idle ]
device 3:                        [idle][F][B][idle ]

utilization = 1/t     (t = pipeline stages)
```

The idle time is the **bubble**. With `t` stages, the naive schedule wastes `(t-1)/t` of the compute.

### 6.3 Micro-batching

Split the global batch into `m` micro-batches and interleave:

```
device 0: [F1][F2][F3][F4][    ][B4][B3][B2][B1]
device 1:     [F1][F2][F3][F4][ ][B4][B3][B2][B1]
device 2:         [F1][F2][F3][F4][B4][B3][B2][B1]
device 3:             [F1][F2][F3][F4][B4][B3][B2][B1]
```

Bubble fraction becomes `(t-1) / (t-1+m)`. With `t = 4` and `m = 32`, the bubble is `3/35 ≈ 8.6%`.
**More micro-batches means a smaller bubble**, at the cost of more per-micro-batch overhead.

### 6.4 Schedules

| Schedule | Bubble | Memory | Complexity |
|---|---|---|---|
| GPipe | `(t-1)/(t-1+m)` | All micro-batch activations held until backward | Low |
| 1F1B (PipeDream) | Same asymptotically | Only `t` micro-batches' activations in flight | Medium |
| Interleaved 1F1B | `(t-1)/(t-1+m*v)` with `v` virtual stages | More | High |
| Zero bubble | ~0 | Separates weight-gradient computation from the backward pass | High |

1F1B is the standard default: it bounds activation memory while keeping the bubble small.

### 6.5 MoE and pipeline parallelism

MoE layers are **heavier per layer** than dense layers, because the expert pool is large even though
only `k` experts run. With uneven layer weights, pipeline stages have unequal compute:

```
if stages are split evenly by LAYER COUNT but MoE layers cost more than attention-only layers,
then stages containing more MoE work become stragglers
```

For a homogeneous Transformer where every layer has an MoE block, this is not an issue — all layers
cost the same. MoMQGE is homogeneous in this sense (all 4 layers are identical), so a straightforward
layer split works.

But with `L = 4`, pipeline parallelism offers only `t ≤ 4` stages, and the bubble at small `m` would
be large. **Pipeline parallelism is not useful at MoMQGE's depth.** It becomes relevant at `L ≥ 24`.

### 6.6 A quantization-specific pipeline consideration

If different layers had different precision profiles, pipeline stage costs would diverge further. MoMQGE
applies the same precision map at every layer, so this does not arise. It would arise in a design that
used, say, FP16 experts in early layers and ternary in later layers — a layer-varying precision
schedule, which is an interesting idea but not MoMQGE.

---

## 7. Expert parallelism — the MoE axis

This is the parallelism axis that MoE introduces and that MoMQGE would eventually need.

### 7.1 The mechanism

Shard **experts** across devices rather than sharding each expert's weights. With `E` experts and EP
degree `e`, device `i` holds experts `[i*E/e, (i+1)*E/e)` in full.

```
E = 10, EP = 2:
   device 0 : experts 0,1,2,3,4     (both INT8 experts here)
   device 1 : experts 5,6,7,8,9     (all ternary)

E = 10, EP = 5:
   device 0 : experts 0,1   (both INT8)
   device 1 : experts 2,3
   device 2 : experts 4,5
   device 3 : experts 6,7
   device 4 : experts 8,9
```

Every device still computes the router (replicated), but only the experts it owns.

### 7.2 The all-to-all

A token on device 0 may be routed to expert 7, which lives on device 1. So tokens must **move**:

```
FORWARD:
   1. each device computes router logits for its local tokens
   2. ALL-TO-ALL #1: send each token to the device(s) holding its selected expert(s)
   3. each device runs its local experts on the tokens it received
   4. ALL-TO-ALL #2: send expert outputs back to the originating device
   5. each device aggregates locally with its gate weights

BACKWARD: the same two collectives in reverse
```

**Two all-to-all collectives per MoE layer per forward pass, and two more in backward.** With `L` MoE
layers that is `4L` all-to-alls per training step.

### 7.3 Communication volume

Per MoE layer, per direction:

```
each of N tokens is sent to k devices (k = 2), carrying d values in FP16
   volume = N * k * d * 2 bytes

for MoMQGE at B = 32, T = 256, d = 256, k = 2:
   N = 8192 tokens
   volume = 8192 * 2 * 256 * 2 = 8.4 MB per all-to-all, per layer, per direction
   x 4 layers x 2 directions (fwd) = 67 MB per forward pass
   x 2 for backward                 = 134 MB per step
```

Compare with tensor parallelism's all-reduce volume for the same configuration:

```
TP: 2 all-reduces per layer, each ~2 * N * d * 2 bytes = 8.4 MB (ring: 2(D-1)/D factor)
   x 4 layers = 67 MB per forward, similar order of magnitude
```

So EP and TP have comparable communication volume at this shape. The difference is **pattern**: EP's
all-to-all is irregular and its cost depends on the routing distribution, while TP's all-reduce is
fixed and predictable.

### 7.4 The load-imbalance problem

All-to-all cost depends on **how many tokens go where**. With a perfectly balanced router, every device
sends and receives `N*k/e` tokens. With an imbalanced router:

```
device holding a popular expert receives far more tokens than it can process
   -> straggler
   -> all other devices wait at the second all-to-all
   -> utilization collapses
```

This is why **load balancing is a systems requirement, not just a quality requirement**. The
auxiliary loss of [Document 05 §6](05-mixture-of-experts.md#6-load-balancing-the-auxiliary-loss)
serves double duty: it prevents expert collapse for quality reasons *and* prevents device stragglers
for throughput reasons.

### 7.5 MoMQGE's heterogeneous experts under EP — the sharp problem

Here is where MoMQGE's design creates a genuinely novel systems difficulty.

Under EP, devices hold **different precision experts**:

```
E = 10, EP = 2:
   device 0 : experts 0,1 (INT8) + 2,3,4 (ternary)      -> mixed precision on one device
   device 1 : experts 5..9 (all ternary)                -> uniform ternary
```

Consequences:

| Issue | Detail |
|---|---|
| **Unequal memory per device** | INT8 experts are 4x larger (packed) than ternary. Device 0 holds more bytes than device 1. A naive equal-expert-count split is **not** an equal-memory split |
| **Unequal compute per device** | INT8 and ternary kernels have different throughput. Even with equal token counts, device times differ |
| **Two kernel families per device** | Device 0 needs both an INT8 grouped GEMM and a ternary grouped GEMM |
| **Balancing loss is global** | `frac_e` must be reduced across devices to compute the balance loss correctly, adding a collective |

**Memory-balanced EP sharding** would assign experts so that each device holds equal *bytes*:

```
bytes per expert (packed):  INT8 = 393,216    ternary = 98,304
total pool per layer     :  2*393,216 + 8*98,304 = 1,572,864 bytes
per device at EP = 2     :  786,432 bytes

   device 0 : 2 INT8 experts                    = 786,432 bytes   EXACTLY
   device 1 : 8 ternary experts                 = 786,432 bytes   EXACTLY
```

The mixed inventory splits **perfectly by precision group at EP = 2**. That is a pleasing structural
property of the 2-and-8 design and worth noting: MoMQGE's precise group and capacity group have
**identical packed memory**, so a precision-aligned EP=2 shard is automatically memory-balanced.

At EP = 4 it does not split so cleanly (2 INT8 experts cannot be divided across 4 devices without
splitting individual experts, which would require TP within EP). Practical EP degrees for MoMQGE are
therefore **1, 2, 5, or 10** — the divisors of the group structure — or else EP must be combined with
TP.

### 7.6 EP combined with TP and DP

Real large-MoE deployments use all three:

```
EP  : shard experts across devices           (handles expert-pool memory)
TP  : shard each expert's weights            (handles per-expert size; usually TP=1 for experts)
DP  : replicate for throughput               (handles batch)
```

A common layout: `EP × DP` with `TP = 1` for experts and `TP > 1` for attention (which is shared and
not expert-parallel). Attention and experts then have **different parallelism degrees**, requiring a
reshuffle of activations between the attention and MoE sublayers. That reshuffle is itself a
collective.

This is the architecture of most production MoE systems and it is genuinely complex. It is also
**entirely out of scope for MoMQGE's prototype** and should be described in the paper only as future
work.

---

## 8. Sequence and context parallelism

### 8.1 The problem

Attention is `O(T^2)`. At `T = 256` that is trivial; at `T = 128k` the score matrix alone is
`128k^2 * 2 bytes = 34 GB` per head per sequence. Something must give.

### 8.2 Sequence parallelism (with TP)

In Megatron-style TP, the regions *outside* the tensor-parallel matmuls — the norms and the dropout —
are replicated across TP devices. Sequence parallelism shards those regions along the **sequence**
dimension instead, replacing the TP all-reduce with an all-gather + reduce-scatter pair. Same
communication volume, but activation memory in the non-TP regions drops by `1/t`.

Free win when TP is already in use. Does not help MoMQGE at `L = 4`, `T = 256`.

### 8.3 Context parallelism

Shard the **sequence** across devices for the attention computation itself. Each device holds
`T/cp` positions' `Q`, and the full `K`, `V` (or shards of them, with ring-style communication).

Ring attention is the standard implementation: devices pass `K`/`V` blocks around a ring, computing
partial attention with online softmax rescaling, so no device ever holds the full `T x T` score matrix.

Relevant only at long context. MoMQGE's `T = 256` makes it irrelevant — but the **scale-up path** may
want longer context, and the positional-encoding choice
([Document 01 §7.5](01-architecture-overview.md#75-momqge-status--an-open-decision)) determines
whether extension is even possible. RoPE enables it; learned absolute embeddings cap the context at
`T_max`.

---

## 9. Composing the axes: 3D and 4D parallelism

### 9.1 The device grid

Modern frameworks express parallelism as a **multi-dimensional device mesh**:

```
total GPUs = DP × TP × PP × EP × CP

example: 512 GPUs = DP 8 × TP 4 × PP 4 × EP 4
```

Each axis is an independent dimension of the mesh; a device is identified by its coordinate
`(dp, tp, pp, ep)`. Collectives happen within the sub-groups along each axis.

### 9.2 Placement rules of thumb

Order the axes by communication intensity, and place the most intensive on the fastest interconnect:

```
TP   : heaviest (2 collectives per layer, on the critical path)  -> WITHIN a node, NVLink
EP   : heavy (2 all-to-alls per MoE layer, data-dependent)      -> within a node if possible
CP   : heavy at long context                                     -> within a node
PP   : light (activations at stage boundaries only)              -> ACROSS nodes
DP   : lightest per-device (ring all-reduce, amortized)          -> ACROSS nodes, outermost
```

A typical 4-node × 8-GPU layout:

```
TP = 8   (within node, NVLink)
PP = 4   (across nodes)
DP = 1   (no replication)
EP = 8   (within node, aligned with TP or orthogonal)
```

### 9.3 Constraints from MoMQGE's shape

| Axis | Constraint | Max useful degree |
|---|---|---|
| TP | `n_heads = 4` must be divisible by TP; `d_ff = 512` should not go below ~64 per device | **4** |
| PP | `L = 4` layers | **4** (and the bubble makes it useless — §6.5) |
| EP | `E = 10`, and the precision-group structure favors 1, 2, 5, 10 | **10** |
| DP | Unbounded | — |
| CP | `T = 256` | irrelevant |

So the starter configuration has **very little parallelism headroom by construction**. This is not a
defect — it is a prototype. But it does mean that scaling MoMQGE requires changing the shape
(more heads, more layers, larger `d_ff`) and not just adding devices. Those changes interact with the
precision design and are discussed in §13.

---

## 10. Communication analysis

### 10.1 Collective operation costs

For a message of `M` bytes over `D` devices with bandwidth `β` and latency `α`:

| Collective | Volume per device | Latency terms | Notes |
|---|---|---|---|
| Broadcast | `M` | `α(D-1)` | — |
| Reduce | `M` | `α(D-1)` | — |
| All-reduce (ring) | `2M(D-1)/D` | `2α(D-1)` | Volume-independent of `D` in the limit |
| Reduce-scatter | `M(D-1)/D` | `α(D-1)` | Half of all-reduce |
| All-gather | `M(D-1)/D` | `α(D-1)` | Half of all-reduce |
| **All-to-all** | `M(D-1)/D` | `α D(D-1)` | **Latency scales quadratically** — the expensive part |

The all-to-all's quadratic latency term is why expert parallelism struggles at high EP degrees with
small messages. MoMQGE's all-to-all messages would be small (`d = 256` FP16 = 512 bytes per token per
expert), so it would be **latency-bound, not bandwidth-bound**. At small scale this makes EP
particularly unattractive.

### 10.2 Overlap

Communication can be hidden behind computation:

- **DP gradient all-reduce** overlaps with backward — start reducing layer `L`'s gradients while layer
  `L-1` is still computing. Standard and effective.
- **FSDP parameter all-gather** overlaps with the previous layer's compute (prefetching).
- **TP all-reduce** generally **cannot** overlap — it is on the critical path within a layer.
- **EP all-to-all** can partially overlap with local expert computation, but the dependency is tight.

This is why TP is kept within a node and DP is pushed outward: TP's non-overlappable communication
needs the fastest link.

### 10.3 MoMQGE communication summary at scale

Assuming a hypothetical scaled-up MoMQGE with `L = 32`, `E = 64`, `k = 2`, `d = 4096`, EP = 8:

```
per MoE layer:
   all-to-all volume = N * k * d * 2 bytes
   at N = 4096 tokens/micro-batch:  4096 * 2 * 4096 * 2 = 67 MB per all-to-all
   x 2 (fwd) x 2 (bwd) x 32 layers = 8.6 GB per step

per attention layer (if TP = 8):
   all-reduce volume ~ 2 * N * d * 2 = 67 MB
   x 2 (attn + would-be FFN, but FFN is MoE) x 2 (fwd+bwd) x 32 = 4.3 GB per step
```

Total ~13 GB of collective traffic per training step. At 400 Gb/s InfiniBand (~50 GB/s effective), that
is ~0.26 s per step of pure communication — significant but overlappable. At 10 GbE it is prohibitive.

**This arithmetic is illustrative only** — it describes a model that does not exist and whose shape is
not specified. It is included to show that the scale-up path is a *systems* problem with real numbers
attached, not a matter of "just train it bigger."

---

## 11. Scaling laws and MoE

### 11.1 Dense scaling laws

Empirically, for dense Transformers, loss follows a power law in each of three quantities:

```
L(N) ∝ N^(-alpha_N)      N = parameters
L(D) ∝ D^(-alpha_D)      D = data tokens
L(C) ∝ C^(-alpha_C)      C = compute (FLOPs)

with alpha_N ≈ 0.076, alpha_D ≈ 0.095 (Kaplan et al.); revised by Hoffmann et al. ("Chinchilla")
to suggest N and D should grow roughly EQUALLY, ~20 tokens per parameter
```

The practical output is the **compute-optimal** recipe: for a given compute budget, there is an optimal
`(N, D)` pair, and models trained far from it waste compute.

### 11.2 How MoE changes the picture

MoE decouples `N` (total parameters) from `N_active` (parameters used per token). Scaling-law studies
of MoE suggest:

- Loss scales with **`N_active` and `D`** much as a dense model's does with `N` and `D`.
- Total `N` beyond some multiple of `N_active` gives **diminishing returns** — adding experts increases
  capacity but each expert sees less data, so per-expert quality falls.
- There is an optimal `E` for a given `D`: too few experts underuses the memory budget; too many
  under-trains each expert.

This directly bears on MoMQGE's ablation "ternary pool size: 8, 16, 32, 64 experts at fixed memory"
(manuscript §9). The prediction from scaling-law reasoning is that **additional ternary experts will
help up to a point determined by the token budget, then stop helping.** At the starter scale's
~1B tokens and ~25M parameters, the data-per-expert ratio is already thin at `E = 10`; going to
`E = 64` would give each expert ~1/6th the data. **The ablation is likely to show saturation early.**
That is a hypothesis, not a result.

### 11.3 The MoMQGE-specific scaling question

MoMQGE introduces a quantity that dense and uniform-MoE scaling laws do not have: the **precision
mix**. The natural extension:

```
L(N_int8, N_ternary, D) = ?
```

Does a given total byte budget do better with more INT8 experts or more ternary experts? The
manuscript's "precise memory share: 10%, 25%, 50%" ablation is exactly a slice through this surface.
Three points on a curve is enough to see whether it has an interior optimum, a monotone trend, or is
flat.

**A flat curve would be the most damaging outcome** — it would say the precision allocation does not
matter, which undercuts the entire premise. A monotone curve toward 0% precise would say "all-ternary
is best" (baseline A wins). A monotone curve toward 50% would say "INT8 is best" (a variant not in the
comparison). Only an **interior optimum near 20%** would support the design as specified.

This is worth stating plainly in the paper, because it clarifies what the ablation is really testing
and what outcomes are possible.

### 11.4 Scale-transfer risk

The manuscript lists this in §11: *"a result on a roughly 20M-parameter prototype may not transfer to
billion-parameter language models or different routing distributions."*

Specific mechanisms by which transfer could fail:

| Mechanism | Direction |
|---|---|
| At larger `d`, ternary experts have more parameters to average over, so quantization error per *function* may be smaller (more redundancy) | Favors ternary at scale — MoMQGE's premise weakens |
| At larger scale, routing specialization is more likely to emerge because there is more signal | Favors MoMQGE |
| At larger `E`, the precise group's 20% share corresponds to more absolute experts | Neutral |
| Larger models are more robust to quantization generally (over-parameterization absorbs error) | Favors ternary at scale |
| Exact-task capability may emerge only above a capability threshold that the prototype never reaches | Makes the prototype result uninformative either way |

The last is the most serious. If exact arithmetic requires a model size the prototype cannot reach, then
**no variant will succeed**, and the comparison measures noise. The pilot run recommended in
[Document 03 §2.2](03-training-pipeline.md#22-why-corpus-choice-is-an-experimental-design-decision)
exists partly to check this: if all variants score near zero on the exact task, the task is too hard
for the scale and must be made easier before the main experiment.

---

## 12. MoMQGE at starter scale: what is actually needed

Consolidating §2.4 and §9.3.

### 12.1 Hardware

```
model states       :  350 MB
activations        :  354 MB
logits             :  262 MB
dataset (mmap)     :  not resident
---------------------------------
peak               : ~1.0 - 1.5 GB
```

**One consumer GPU with 8 GB, or a laptop with unified memory, is sufficient.** There is no
distributed-training requirement whatsoever.

### 12.2 Recommended configuration

| Setting | Value | Reason |
|---|---|---|
| Devices | **1** | No parallelism needed; eliminates an entire class of nondeterminism and bugs |
| Data parallelism | None | Throughput comes from running multiple *runs* in parallel, not multiple devices per run |
| ZeRO/FSDP | None | Would complicate the ternary scale for no benefit (§4.4) |
| Tensor parallelism | None | `h = 4`, `d_ff = 512`; unnecessary and would add collectives |
| Pipeline parallelism | None | `L = 4`; bubble would dominate (§6.5) |
| Expert parallelism | None | `E = 10`, pool is 6.3 MB packed (§4.5 of Document 04) |
| Activation checkpointing | Optional | Not needed for memory; may help if `B` is raised |
| Mixed precision | FP16 autocast + FP32 master | Per spec |
| Gradient accumulation | If `B > memory allows` | Unlikely at this scale |

### 12.3 Throughput strategy for the run matrix

The real scaling need is **running 40+ experiments** ([Document 03 §12.3](03-training-pipeline.md#123-run-matrix)).
The efficient approach:

```
run-level parallelism, not model-level:
   - each (variant, seed, LR) combination is an independent process
   - schedule as many concurrent processes as devices allow
   - no inter-process communication at all
   - trivially reproducible: each run is a single-device run
```

This is embarrassingly parallel and requires no distributed framework. It is also the most
reproducible configuration, since single-device runs avoid all-reduce nondeterminism (§3.6).

---

## 13. The MoMQGE scale-up path

What would have to change to test the same hypothesis at a scale where the answer matters more. This
is speculative planning, clearly labelled as such — the manuscript does not specify a scale-up.

### 13.1 Stage 1: a meaningful single-GPU model

```
L        : 4   -> 12
d_model  : 256 -> 768
n_heads  : 4   -> 12
d_ff     : 512 -> 1536
V        : 16k -> 32k
T        : 256 -> 1024
E        : 10  -> 16 (2 INT8 + 14 ternary, keeping the ~20% precise share)
k        : 2   -> 2

parameter estimate: ~150-250M total, expert pool ~100M
memory: ~10-20 GB in QAT -> still one large GPU (A100/H100 80GB) comfortably
```

Changes required: the ternary scale is still per-tensor and fine on one device; no parallelism needed.
This is the natural next step and preserves every design property.

### 13.2 Stage 2: multi-GPU, data + expert parallel

```
L        : 24
d_model  : 1536
E        : 64 (8 INT8 + 56 ternary)
k        : 2
parameters: ~2-4B total, expert pool dominates

requires: EP = 4-8, DP = 4-8, possibly TP = 2 for attention
new problems:
   - all-to-all latency at small d (§10.1)
   - memory-balanced EP sharding with heterogeneous precisions (§7.5)
   - mixed-precision grouped GEMM (Document 05 §8.4)
   - routing-dependent straggler devices (§7.4)
```

At this stage the systems problems of §7 become the dominant engineering effort, and they are exactly
the problems MxMoE (reference [2]) addresses. MoMQGE would need either to build that machinery or to
adopt it.

### 13.3 Stage 3: what ternary buys at scale

The interesting asymptotic question. At `E = 256` with 80% ternary:

```
FP16 expert pool  : 256 * 3 * d * d_ff * 2 bytes
ternary pool      : 205 * 3 * d * d_ff * 0.25 bytes  +  51 * 3 * d * d_ff * 1 byte

ratio at d=4096, d_ff=11008:
   FP16     : 256 * 135M * 2  = 69 GB per layer
   MoMQGE   : 205 * 135M * 0.25 + 51 * 135M * 1 = 6.9 + 6.9 = 13.8 GB per layer
   -> 5x reduction
```

That is the scale at which the memory argument becomes compelling and expert parallelism degrees can
be reduced. **The prototype cannot demonstrate this**, and the paper should not imply that it does. It
can only demonstrate the *quality* half of the trade — that mixed precision does not destroy exact-task
performance — and leave the memory half to arithmetic plus future systems work.

---

## 14. How quantization changes the parallelism calculus

A synthesis section, because the interaction is subtle and mostly works in MoMQGE's favour.

### 14.1 Quantization reduces the pressure that motivates parallelism

| Pressure | Unquantized | MoMQGE quantized | Effect |
|---|---|---|---|
| Expert pool memory | `E * 3 * d * d_ff * 2` bytes | `0.2E * ... * 1 + 0.8E * ... * 0.25` | **~5x reduction** → higher `E` fits on one device → less EP needed |
| Attention memory | `4 * d * d * 2` per layer | `4 * d * d * 1` per layer | 2x reduction → less TP pressure |
| Embedding memory | `V * d * 2` | `V * d * 1` | 2x reduction |
| Communication volume (EP all-to-all) | `N * k * d * 2` bytes | **unchanged** | Activations are still FP16 — quantizing *weights* does not reduce *activation* traffic |

The last row is important and easy to get wrong. **Weight quantization does not reduce collective
communication volume**, because collectives carry activations, not weights. So quantization helps the
*memory* axis of parallelism but not the *communication* axis.

Unless activations are quantized too — which MoMQGE does quantize (per-token INT8) but then
dequantizes to FP16 for the matmul. A real deployment could keep the all-to-all payload in INT8,
halving EP communication. That is a genuine, non-obvious systems benefit of the activation
quantization already in the spec, and it would require the dispatch to carry INT8 payloads with their
per-token scales. Worth noting as a deployment optimization.

### 14.2 Quantization complicates sharding

| Quantizer | Shardable along rows? | Shardable along columns? | Shardable arbitrarily? |
|---|---|---|---|
| INT8 per-output-channel | **Yes** (scale groups intact) | No (scales split) | No |
| Ternary per-tensor abs-mean | **No** (scale needs a global reduction) | No | No |
| Per-token activation | n/a (activations not sharded by ZeRO) | — | Yes along the token axis |

The ternary per-tensor scale is the recurring obstacle (§4.4, §5.5). Two structural responses:

1. **Change the ternary scale granularity to per-output-channel**, making it shardable like INT8. This
   is a **deviation from the spec** (`ternary_scale: absmean`) and would change the quantizer's
   behaviour — a per-channel abs-mean scale is finer-grained and would reduce quantization error,
   possibly improving the ternary experts. It would also break the comparison against MoTE and BitNet,
   which use per-tensor scales. Not recommended for the baseline; a legitimate ablation.
2. **Keep per-tensor and accept the reduction.** One fused scalar all-reduce per layer over all ternary
   tensors. Cheap in bytes, costly in launches (§5.5).

### 14.3 Quantization changes what "balanced" means for EP

Under EP with heterogeneous precisions, the natural sharding unit is **bytes, not experts** (§7.5).
MoMQGE's 2-and-8 split happens to be exactly memory-balanced at EP = 2, which is a convenient
structural coincidence worth mentioning in the paper's systems discussion. It also means the precision
groups align with device groups, so each device runs **one kernel family** at EP = 2 — no
mixed-precision grouped GEMM needed. That is a substantial simplification and may be the single most
deployment-friendly property of the specific 2/8 ratio.

```
EP = 2 layout:
   device 0 : experts 0,1   -> INT8 grouped GEMM only
   device 1 : experts 2..9  -> ternary grouped GEMM only
   no device needs both kernels
```

This is a real finding available from pure structural analysis, and it argues for the 2/8 ratio on
systems grounds independent of the quality hypothesis.

---

## 15. Failure modes

| Failure | Symptom | Cause | Fix |
|---|---|---|---|
| OOM despite a "small" model | Crash at the first step | Logits tensor forgotten (§2.4: 262 MB); or `B` too large | Chunk the loss over the sequence; reduce `B` |
| Weights diverge across DP ranks | Loss differs per device | A missed all-reduce, or a nondeterministic op before the sync | Verify with a weight-hash comparison across ranks |
| Ternary scale wrong under sharding | Ternary invariant A1 fails, or quality collapses | `mean(\|W\|)` computed on a shard | All-gather before quantizing, or fuse the scale reduction (§4.4, §5.5) |
| Pipeline bubble dominates | Utilization < 30% | Too few micro-batches for the stage count | Increase `m`; or do not use PP at `L = 4` (§6.5) |
| EP straggler | One device consistently slower | Routing imbalance (§7.4) | Balance loss; capacity factor; monitor per-device token counts |
| All-to-all latency bound | EP scaling is sublinear or negative | Small messages, quadratic latency term (§10.1) | Increase EP message size by batching tokens; reduce EP degree |
| Activation checkpointing changes routing | Gradients silently wrong | Recomputed router differs from the original | Pin routing decisions; verify determinism (§4.5) |
| TP degree does not divide `n_heads` | Crash or silent padding | `h = 4` with TP = 8 | TP ≤ 4 for the starter shape (§5.6) |
| Nondeterminism blamed on a bug | Irreproducible results across device counts | All-reduce ordering (§3.6) | State the limitation; compare statistically across seeds |
| Scale-up claim without a run | Paper implies the prototype demonstrates large-scale savings | Rhetoric outrunning evidence | §13.3; state explicitly what the prototype can and cannot show |

---

## 16. Checklist

**Starter scale**

- [ ] Confirmed by measurement that the full training footprint fits on one device (~1.0–1.5 GB, §2.4).
- [ ] **No** parallelism enabled: no DP, ZeRO, TP, PP, EP, or CP.
- [ ] Run-matrix throughput achieved by concurrent single-device processes, not by multi-device runs.
- [ ] The logit tensor is included in the activation-memory estimate and, if necessary, the loss is
      chunked over the sequence dimension.
- [ ] Hardware and library versions recorded per run.

**Design constraints recorded**

- [ ] TP degree limited by `n_heads = 4` and `d_ff = 512`.
- [ ] PP not useful at `L = 4`.
- [ ] EP degrees that respect the precision-group structure are 1, 2, 5, 10.
- [ ] At EP = 2 the precision groups align with device groups and are exactly memory-balanced (§14.3).
- [ ] The ternary per-tensor abs-mean scale is **not locally computable under sharding**; the
      mitigation is recorded (§4.4, §14.2).
- [ ] Weight quantization does **not** reduce collective communication volume, which carries
      activations (§14.1).

**Scale-up path**

- [ ] Any scale-up changes the model shape (`L`, `d`, `h`, `d_ff`, `E`, `T`), not just the device count.
- [ ] The precision map and the ~20% precise share are preserved when `E` grows.
- [ ] Mixed-precision grouped GEMM identified as the Stage-2 engineering blocker.
- [ ] The paper states explicitly which memory savings are **computed** (arithmetic on packed shapes)
      and which are **measured** (requiring real kernels), and that the prototype measures neither
      latency nor deployed memory.
- [ ] Scaling-law reasoning about the ternary-pool-size ablation is labelled as a prediction, not a
      result (§11.2).
- [ ] The possibility that the precise-memory-share curve is **flat** is acknowledged as a real
      outcome (§11.3).
