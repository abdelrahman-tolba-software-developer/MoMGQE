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
    MLPRouter,
    MoMQGE,
    CausalSelfAttention,
    MoELayer,
    RMSNorm,
    RoPE,
    SwiGLUExpert,
    build_model,
    route,
)

SEED = 1234

# First-step cross-entropy of `_tiny_cfg()` under `torch.manual_seed(SEED)`, measured on CPU FP32 and
# reproducible to the last bit across repeats. Re-derived ONCE for v2 (docs/03 §9 anchor protocol): the
# router grew from 2,560 to 99,978 params per layer, and because `_init_weights` draws from the global
# RNG in registration order every parameter created after the router shifts. The tolerance is deliberately
# tight -- this locks the init scheme, not merely "CE is near log V", which the looser assertion above
# already covers.
FIRST_LOSS_ANCHOR = 4.170958


def _tiny_cfg(
    *,
    d_model: int = 32,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 64,
    vocab_size: int = 64,
    context_length: int = 16,
    num_experts: int = 5,
    top_k: int = 2,
    router_hidden: int = 16,
    router_hidden_2: int = 16,
) -> RunConfig:
    """Build a small-but-valid :class:`RunConfig` for fast model tests.

    Args:
        d_model: Residual width.
        n_heads: Attention heads (must divide ``d_model``).
        n_layers: Number of blocks.
        d_ff: SwiGLU hidden width.
        vocab_size: Vocabulary.
        context_length: Max sequence length.
        num_experts: Size of the (homogeneous) expert inventory.
        top_k: Experts per token.
        router_hidden: First MLP-router width; the schema floors it at 16.
        router_hidden_2: Second MLP-router width.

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
    moe = MoEConfig(
        num_experts=num_experts,
        top_k=top_k,
        router_hidden=router_hidden,
        router_hidden_2=router_hidden_2,
    )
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


def _uniform_probs(experts: int) -> torch.Tensor:
    """Return an ``[experts, 4]`` uniform precision table (the ``alpha = 0`` step-0 state)."""
    return torch.full((experts, 4), 0.25)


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


def test_router_returns_raw_logits_and_route_selects() -> None:
    """The router emits logits; softmax/top-k/renorm happen downstream in :func:`route` (docs/05 §13.1)."""
    torch.manual_seed(SEED)
    router = MLPRouter(32, num_experts=5, hidden=16, hidden_2=16, input_dtype="fp32")
    logits = router(torch.randn(40, 32))
    assert logits.shape == (40, 5)
    # Raw logits, NOT probabilities: rows must not sum to 1, and the range is unconstrained.
    assert not torch.allclose(logits.sum(dim=-1), torch.ones(40), atol=1e-6)
    assert not bool((logits >= 0).all())
    assert not hasattr(router, "topk_indices")

    selection = route(logits, top_k=2)
    assert selection.topk_indices.shape == (40, 2)
    assert selection.topk_weights.shape == (40, 2)
    assert torch.allclose(selection.topk_weights.sum(dim=-1), torch.ones(40), atol=1e-5)
    assert torch.allclose(selection.router_probs.sum(dim=-1), torch.ones(40), atol=1e-5)
    assert selection.router_probs.dtype == torch.float32  # softmax is taken in FP32, never FP16


def test_route_validates_topk() -> None:
    """``top_k`` is validated against the expert count at selection time, not router build time."""
    logits = torch.randn(4, 4)
    with pytest.raises(ValueError):
        route(logits, top_k=5)
    with pytest.raises(ValueError):
        route(logits, top_k=0)


def test_expert_param_count_and_precision_argument() -> None:
    """A SwiGLU expert has ``3 * d * d_ff`` params and takes precision as a forward argument."""
    torch.manual_seed(SEED)
    expert = SwiGLUExpert(32, 64)
    params = sum(p.numel() for p in expert.parameters())
    assert params == 3 * 32 * 64  # docs/01 §10: 3 matrices, no bias
    x = torch.randn(10, 32)
    assert expert(x, _uniform_probs(1)[0]).shape == (10, 32)
    # Precision is no longer a construction-time constant, so a fresh expert reports the soft mixture.
    assert expert.gate.precision == "soft"


def test_expert_rejects_bad_geometry() -> None:
    """An expert validates its widths (precision is a runtime argument, so nothing to reject there)."""
    with pytest.raises(ValueError):
        SwiGLUExpert(0, 64)
    with pytest.raises(ValueError):
        SwiGLUExpert(32, 0)


def test_moe_layer_dispatch_processes_all_tokens() -> None:
    """The MoE returns ``[B, T, d]`` and dispatches every token to ``top_k`` experts (docs/05 §8)."""
    torch.manual_seed(SEED)
    moe = MoELayer(32, 64, num_experts=5, top_k=2, router_hidden=16, router_hidden_2=16)
    x = torch.randn(4, 8, 32)
    out, losses, metrics = moe(x, _uniform_probs(5))
    assert out.shape == x.shape
    assert torch.isfinite(losses.balance) and torch.isfinite(losses.z)
    # Homogeneous inventory: the two-pool split is gone, so all experts are structurally identical.
    assert len(moe.experts) == 5
    assert {type(e).__name__ for e in moe.experts} == {"SwiGLUExpert"}
    assert len({tuple(p.shape for p in e.parameters()) for e in moe.experts}) == 1


def test_build_model_shape_and_first_loss_anchor() -> None:
    """build_model produces the right logits shape and a first CE near ``log(V)`` (docs/03 §9)."""
    torch.manual_seed(SEED)
    cfg = _tiny_cfg()
    model = build_model(cfg)
    assert isinstance(model, MoMQGE)
    ids = torch.randint(0, cfg.model.vocab_size, (4, 12))
    model.eval()
    with torch.no_grad():
        logits, losses, metrics = model(ids)
    assert logits.shape == (4, 12, cfg.model.vocab_size)
    targets = torch.randint(0, cfg.model.vocab_size, (4, 12))
    ce = F.cross_entropy(logits.reshape(-1, cfg.model.vocab_size), targets.reshape(-1))
    assert abs(float(ce) - torch.tensor(float(cfg.model.vocab_size)).log().item()) < 1.5
    assert torch.isfinite(losses.balance) and torch.isfinite(losses.z) and torch.isfinite(losses.budget)
    # The v2 objective's four terms are all reported; `aux_loss` remains as the v1 balance alias.
    assert "share_high_precision" in metrics and "precision_entropy" in metrics
    assert metrics["aux_loss"] == pytest.approx(metrics["balance_loss"])
    # budget_value at the uniform init is exactly E * mean(physical costs) = 5 * 4.0.
    assert metrics["budget_value"] == pytest.approx(5 * 4.0)
    # Anchor: seed 1234 -> this CE. Re-derived once for v2 because the router grew 39x, which shifts
    # every later draw from the global RNG; the expert init distribution itself is unchanged.
    assert float(ce) == pytest.approx(FIRST_LOSS_ANCHOR, abs=2e-3)


def test_model_backprop_updates_router_and_embeddings() -> None:
    """Gradients reach the router MLP, the controller logits and both quantized tables."""
    torch.manual_seed(SEED)
    model = build_model(_tiny_cfg())
    ids = torch.randint(0, 64, (4, 12))
    logits, losses, _ = model(ids)
    (logits.mean() + losses.balance + losses.z + losses.budget).backward()
    router = model.blocks[0].moe.router
    assert router.net[0].weight.grad is not None
    assert router.net[4].bias.grad is not None
    assert model.tok_emb.weight.grad is not None
    assert model.lm_head.weight.grad is not None
    # The controller's gradient flows ONLY through `probs`; if an STE detached the whole mixture this
    # assertion fails, which is why it is duplicated here as a model-level guard.
    assert model.precision.alpha.grad is not None
    assert model.precision.alpha.grad.abs().sum() > 0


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
