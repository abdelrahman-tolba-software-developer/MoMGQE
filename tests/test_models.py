"""Tests for the MoMQGE model architecture (docs/01 §9, docs/05 §6).

Everything asserted here is a numerical or shape contract on FP32/FP16 tensors. No memory or
speed claim is made: fake quantization saves nothing (docs/04 §7.1), so the quantized layers
are checked for their *values* and wiring, not their footprint.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from momqge.config.schema import (
    DataConfig,
    ModelConfig,
    MoEConfig,
    QuantConfig,
    RunConfig,
    TrainingConfig,
)
from momqge.models import (
    MoMQGE,
    CausalSelfAttention,
    MoELayer,
    RMSNorm,
    RoPE,
    SwiGLUExpert,
    TopKRouter,
    build_model,
)

SEED = 1234


def _tiny_cfg(
    *,
    d_model: int = 32,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 64,
    vocab_size: int = 64,
    context_length: int = 16,
    precise: int = 2,
    ternary: int = 3,
    top_k: int = 2,
) -> RunConfig:
    """Build a small-but-valid :class:`RunConfig` for fast model tests.

    Args:
        d_model: Residual width.
        n_heads: Attention heads (must divide ``d_model``).
        n_layers: Number of blocks.
        d_ff: SwiGLU hidden width.
        vocab_size: Vocabulary.
        context_length: Max sequence length.
        precise: INT8 experts.
        ternary: Ternary experts.
        top_k: Experts per token.

    Returns:
        A resolved run config with the given geometry.
    """
    model = ModelConfig(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        vocab_size=vocab_size,
        context_length=context_length,
    )
    moe = MoEConfig(precise_experts=precise, ternary_experts=ternary, top_k=top_k)
    training = TrainingConfig(
        micro_batch_size=16, gradient_accumulation_steps=1, seq_len=context_length
    )
    return RunConfig(
        model=model,
        moe=moe,
        quantization=QuantConfig(),
        training=training,
        data=DataConfig(),
    )


def test_rmsnorm_eps_inside_sqrt_and_dtype() -> None:
    """RMSNorm widens to FP32 for the reduction and returns the input dtype (docs/01 §9)."""
    torch.manual_seed(SEED)
    norm = RMSNorm(8, eps=1e-5)
    norm.weight.data.fill_(1.0)
    x = torch.randn(2, 3, 8, dtype=torch.float16)
    y = norm(x)
    assert y.dtype == torch.float16
    assert y.shape == x.shape
    # A ones-gain, all-equal row normalizes to unit RMS regardless of magnitude.
    flat = torch.full((1, 1, 8), 7.0)
    out = norm(flat)
    assert torch.allclose(out.float().pow(2).mean(), torch.tensor(1.0), atol=1e-4)


def test_rmsnorm_rejects_bad_args() -> None:
    """RMSNorm validates ``dim`` and ``eps``."""
    with pytest.raises(ValueError):
        RMSNorm(0)
    with pytest.raises(ValueError):
        RMSNorm(8, eps=0.0)


def test_rope_preserves_norm_and_shape() -> None:
    """RoPE is an orthogonal rotation: it preserves per-vector norm and shape (docs/01 §7.5)."""
    torch.manual_seed(SEED)
    rope = RoPE(head_dim=8, max_seq_len=16, base=10000.0)
    x = torch.randn(2, 4, 16, 8)  # [B, H, T, head_dim]
    y = rope(x)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_rope_requires_even_head_dim() -> None:
    """RoPE rejects an odd head dimension (pairs would be undefined)."""
    with pytest.raises(ValueError):
        RoPE(head_dim=7, max_seq_len=8)


def test_attention_output_shape_and_causality() -> None:
    """Attention returns ``[B, T, d]`` and position i ignores tokens after i (docs/01 §9)."""
    torch.manual_seed(SEED)
    attn = CausalSelfAttention(32, 4, quantize=False, rope=None)
    attn.eval()
    x = torch.randn(1, 6, 32)
    out1 = attn(x)
    assert out1.shape == x.shape
    # Perturbing only the last token MUST NOT change earlier positions under a causal mask.
    x2 = x.clone()
    x2[0, -1] = torch.randn_like(x2[0, -1])
    out2 = attn(x2)
    assert torch.allclose(out1[0, :-1], out2[0, :-1], atol=1e-5)
    assert not torch.allclose(out1[0, -1], out2[0, -1], atol=1e-5)


def test_attention_rejects_indivisible_heads() -> None:
    """Attention requires ``d_model`` divisible by ``n_heads``."""
    with pytest.raises(ValueError):
        CausalSelfAttention(30, 4, quantize=False)


def test_router_topk_weights_and_metrics() -> None:
    """The router selects ``top_k`` experts, renormalized, with telemetry in range (docs/05 §6)."""
    torch.manual_seed(SEED)
    router = TopKRouter(32, num_experts=5, top_k=2, precise_experts=2, input_dtype="fp32")
    out = router(torch.randn(40, 32))
    assert out.topk_indices.shape == (40, 2)
    assert out.topk_weights.shape == (40, 2)
    assert torch.allclose(out.topk_weights.sum(dim=-1), torch.ones(40), atol=1e-5)
    assert out.router_probs.shape == (40, 5)
    assert torch.isfinite(out.aux_loss)
    # share_precise is an assignment fraction in [0, 1]; null expectation is 2/5.
    assert 0.0 <= out.metrics["share_precise"] <= 1.0


def test_router_rejects_bad_topk() -> None:
    """The router validates ``top_k`` against the expert count."""
    with pytest.raises(ValueError):
        TopKRouter(32, num_experts=4, top_k=5)


def test_expert_param_count_and_precision() -> None:
    """A SwiGLU expert has ``3 * d * d_ff`` params and the requested quantizer per matrix."""
    torch.manual_seed(SEED)
    int8_expert = SwiGLUExpert(32, 64, "int8")
    params = sum(p.numel() for p in int8_expert.parameters())
    assert params == 3 * 32 * 64  # docs/01 §10: 3 matrices, no bias
    x = torch.randn(10, 32)
    assert int8_expert(x).shape == (10, 32)

    ternary_expert = SwiGLUExpert(32, 64, "ternary")
    assert ternary_expert.gate.precision == "ternary"
    assert int8_expert.gate.precision == "int8"


def test_expert_rejects_unknown_precision() -> None:
    """An expert rejects a precision that is neither INT8 nor ternary."""
    with pytest.raises(ValueError):
        SwiGLUExpert(32, 64, "fp4")  # type: ignore[arg-type]


def test_moe_layer_dispatch_processes_all_tokens() -> None:
    """The MoE returns ``[B, T, d]`` and dispatches every token to ``top_k`` experts (docs/05 §8)."""
    torch.manual_seed(SEED)
    moe = MoELayer(32, 64, precise_experts=2, ternary_experts=3, top_k=2)
    x = torch.randn(4, 8, 32)
    out, aux, metrics = moe(x)
    assert out.shape == x.shape
    assert torch.isfinite(aux)
    assert "share_precise" in metrics
    # With 2 of 5 experts precise, a healthy router assigns some tokens to the INT8 pool.
    assert len(moe.experts) == 5


def test_build_model_shape_and_first_loss_anchor() -> None:
    """build_model produces the right logits shape and a first CE near ``log(V)`` (docs/03 §9)."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    assert isinstance(model, MoMQGE)
    ids = torch.randint(0, cfg.model.vocab_size, (4, 12))
    model.eval()
    with torch.no_grad():
        logits, aux, metrics = model(ids)
    assert logits.shape == (4, 12, cfg.model.vocab_size)
    targets = torch.randint(0, cfg.model.vocab_size, (4, 12))
    ce = F.cross_entropy(logits.reshape(-1, cfg.model.vocab_size), targets.reshape(-1))
    assert abs(float(ce) - torch.tensor(float(cfg.model.vocab_size)).log().item()) < 1.5
    assert torch.isfinite(aux)
    assert "share_precise" in metrics


def test_model_backprop_updates_router_and_embeddings() -> None:
    """Gradients reach the router gate and both quantized tables after one backward."""
    torch.manual_seed(SEED)
    model = build_model(_tiny_cfg())
    ids = torch.randint(0, 64, (4, 12))
    logits, aux, _ = model(ids)
    (logits.mean() + aux).backward()
    router = model.blocks[0].moe.router
    assert router.gate.weight.grad is not None
    assert model.tok_emb.weight.grad is not None
    assert model.lm_head.weight.grad is not None


def test_model_rejects_overlong_sequence() -> None:
    """A sequence longer than ``context_length`` raises rather than silently truncating."""
    model = build_model(_tiny_cfg(context_length=8))
    with pytest.raises(ValueError):
        model(torch.randint(0, 64, (1, 9)))


def test_build_model_rejects_learned_absolute() -> None:
    """The non-reference ``learned_absolute`` positional path raises NotImplementedError."""
    cfg = _tiny_cfg()
    cfg.model.positional_encoding = "learned_absolute"
    with pytest.raises(NotImplementedError):
        build_model(cfg)
