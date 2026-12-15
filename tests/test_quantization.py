"""Tests for the MoMQGE fake-quantization package.

Covers the quantizers of ``docs/04`` §8, the STE contract of ``docs/03`` §9.3 (T1/T2/T3), the
invariants A1-A5 of ``docs/04`` §8.5, the quantized layers, and the quantization-error magnitudes of
``docs/04`` §11.

**Fake quantization provides no memory reduction and no speedup** (``docs/04`` §7.1): everything
asserted here is a *numerical* contract on FP32 tensors, not a memory or latency claim. Bit
accounting is not exercised; a ternary symbol is ``log2(3) ~= 1.585`` bits under the
information-theoretic convention and 2 bits under the physical packed (INT2) convention, and the two
MUST NOT be mixed in one number.
"""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from momqge.quantization import (
    BitLinear,
    Int8Linear,
    QuantEmbedding,
    act_quant_int8,
    assert_int8_act_invariant,
    assert_int8_full_range,
    assert_int8_weight_invariant,
    assert_scales_finite_positive,
    assert_ternary_invariant,
    check_all_invariants,
    int8_act_scale,
    int8_scale_stats,
    int8_weight_scale,
    int8_weight_ste,
    latent_weight_norm,
    quantization_error,
    step0_ternary_health,
    ternary_scale,
    ternary_ste,
    ternary_symbol_histogram,
    ternary_zero_fraction,
)

SEED = 1234


@pytest.fixture(autouse=True)
def _deterministic() -> None:
    """Fix the RNG before every test so the measured numbers are reproducible."""
    torch.manual_seed(SEED)


def _offline_ternary_reference(w: Tensor, eps: float = 1e-5) -> Tensor:
    """Quantize-then-dequantize ``w`` offline, independently of the implementation.

    Args:
        w: Latent weight tensor.
        eps: Floor of the abs-mean scale.

    Returns:
        ``alpha * clip(round(w / alpha), -1, 1)`` with ``alpha = max(mean|w|, eps)``.
    """
    alpha = max(float(w.abs().mean().item()), eps)
    return torch.clamp(torch.round(w / alpha), -1.0, 1.0) * alpha


def _offline_int8_weight_reference(w: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Quantize-then-dequantize ``w`` offline with a per-output-channel INT8 scale.

    Args:
        w: Latent weight tensor ``[out, in]``.
        eps: Floor of the per-row maximum.

    Returns:
        A tuple ``(w_hat, scale)`` with ``scale`` of shape ``[out, 1]``.
    """
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=eps) / 127.0
    return torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale, scale


# --------------------------------------------------------------------------------------------
# 1. Ternary A1
# --------------------------------------------------------------------------------------------


def test_ternary_matches_offline_reference_and_satisfies_a1() -> None:
    """Check 1: ``ternary_ste`` matches the offline reference; ``W_hat / alpha`` is in {-1,0,+1}."""
    w = torch.randn(256, 128, dtype=torch.float32) * 0.02

    alpha = ternary_scale(w)
    assert alpha.dim() == 0, "the ternary scale is per-TENSOR: exactly one scalar"
    assert alpha.item() == pytest.approx(float(w.abs().mean().item()))

    w_ste = ternary_ste(w)
    reference = _offline_ternary_reference(w)
    assert torch.equal(w_ste, reference), "the STE forward value must equal the offline reference"

    ratio = w_ste / alpha
    symbols = torch.unique(torch.round(ratio))
    assert set(symbols.tolist()) <= {-1.0, 0.0, 1.0}
    assert float((ratio - torch.round(ratio)).abs().max().item()) == 0.0

    assert_ternary_invariant(w_ste, alpha)  # default tol=0.0: exact

    histogram = ternary_symbol_histogram(w_ste, alpha)
    assert set(histogram) == {"neg", "zero", "pos"}
    assert sum(histogram.values()) == pytest.approx(1.0, abs=1e-6)


def test_ternary_invariant_detects_scale_drift() -> None:
    """A1 must fail loudly on the documented drift bug (a slightly different ``alpha``)."""
    w = torch.randn(64, 64, dtype=torch.float32) * 0.02
    alpha = ternary_scale(w)
    w_hat = ternary_ste(w)

    drifted = w_hat * (1.0 + 1e-6)
    with pytest.raises(AssertionError, match="A1"):
        assert_ternary_invariant(drifted, alpha)

    with pytest.raises(AssertionError, match="A1"):
        assert_ternary_invariant(w_hat, alpha * (1.0 + 1e-6))


def test_ternary_uses_abs_mean_not_abs_max() -> None:
    """An abs-max scale would collapse the tensor to ~100% zeros; abs-mean must not."""
    w = torch.randn(512, 256, dtype=torch.float32) * 0.02
    symbols = torch.round(ternary_ste(w) / ternary_scale(w))
    zero_fraction = float((symbols == 0).float().mean().item())
    assert zero_fraction < 0.5, "abs-max would give ~1.0; the spec requires abs-mean"


# --------------------------------------------------------------------------------------------
# 2. Ternary symbol distribution
# --------------------------------------------------------------------------------------------


def test_ternary_symbol_distribution_at_gaussian_init() -> None:
    """Check 2: a Gaussian init of std 0.02 yields roughly 69% non-zero symbols (accept 0.60-0.78).

    The band is deliberately wide; the measured value is reported by the verification script.
    """
    w = torch.randn(1024, 512, dtype=torch.float32) * 0.02
    alpha = ternary_scale(w)
    histogram = ternary_symbol_histogram(ternary_ste(w), alpha)
    nonzero = histogram["neg"] + histogram["pos"]
    assert 0.60 <= nonzero <= 0.78, f"non-zero fraction {nonzero:.4f} outside the expected band"
    assert histogram["neg"] == pytest.approx(histogram["pos"], abs=0.02)


# --------------------------------------------------------------------------------------------
# 3. INT8 weight A2 / A5
# --------------------------------------------------------------------------------------------


def test_int8_weight_grid_and_full_range() -> None:
    """Check 3: ``W_hat / s`` is integral inside [-127, 127] and each channel uses the full range.

    ``fl(s * q) / s`` recovers ``q`` only up to FP32 rounding, so the test asserts the derived
    bound and the exact lattice identity ``w_hat == scale * codes``.
    """
    w = torch.randn(64, 128, dtype=torch.float32) * 0.02

    scale = int8_weight_scale(w)
    assert scale.shape == (64, 1), "one scale per output channel (per ROW of W)"

    w_hat = int8_weight_ste(w)
    reference, reference_scale = _offline_int8_weight_reference(w)
    assert torch.equal(scale, reference_scale)
    assert torch.equal(w_hat, reference)

    ratio = w_hat / scale
    codes = torch.round(ratio)
    # fl(s * q) / s recovers q only up to FP32 rounding, but w_hat must be exactly s * codes.
    assert float((ratio - codes).abs().max().item()) <= 2.0 * torch.finfo(torch.float32).eps * 127.0
    assert torch.equal(w_hat, scale * codes)
    assert float(codes.min().item()) >= -127.0
    assert float(codes.max().item()) <= 127.0

    assert_int8_weight_invariant(w_hat, scale)
    assert_int8_full_range(w_hat, scale)
    check_all_invariants(w_hat, scale, "int8", full_range=True)


def test_int8_weight_full_range_detects_a_collapsed_channel() -> None:
    """A5 must fail when a channel does not reach ``127 * s_j``."""
    w = torch.randn(16, 32, dtype=torch.float32) * 0.02
    scale = int8_weight_scale(w)
    w_hat = int8_weight_ste(w).clone()
    w_hat[3] = w_hat[3] * 0.5
    with pytest.raises(AssertionError, match="A5"):
        assert_int8_full_range(w_hat, scale)


# --------------------------------------------------------------------------------------------
# 4. INT8 activation A3
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(37, 64), (3, 11, 64), (2, 5, 7, 64)])
def test_int8_activation_grid_for_every_leading_dim(shape: tuple[int, ...]) -> None:
    """Check 4: ``X_hat / s`` is integral inside [-128, 127] for [N, F] and [B, T, F] shapes."""
    x = torch.randn(*shape, dtype=torch.float32)
    scale = int8_act_scale(x)
    assert scale.shape == shape[:-1] + (1,), "one scale per token (per ROW of X)"

    x_hat = act_quant_int8(x)
    ratio = x_hat / scale
    codes = torch.round(ratio)
    # fl(s * q) / s recovers q only up to FP32 rounding, but x_hat must be exactly s * codes.
    assert float((ratio - codes).abs().max().item()) <= 2.0 * torch.finfo(torch.float32).eps * 128.0
    assert torch.equal(x_hat, scale * codes)
    assert float(codes.min().item()) >= -128.0
    assert float(codes.max().item()) <= 127.0

    assert_int8_act_invariant(x_hat, scale)
    check_all_invariants(x_hat, scale, "int8_act")


def test_activation_grid_is_asymmetric_and_must_not_be_fixed() -> None:
    """The spec fixes weights to [-127, 127] and activations to [-128, 127] (docs/04 §8.2/§8.3)."""
    weight_defaults = inspect.signature(int8_weight_ste).parameters
    act_defaults = inspect.signature(act_quant_int8).parameters
    assert weight_defaults["qmin"].default == -127
    assert weight_defaults["qmax"].default == 127
    assert act_defaults["qmin"].default == -128
    assert act_defaults["qmax"].default == 127


def test_activation_scale_is_recomputed_every_forward_pass() -> None:
    """The dynamic per-token quantizer has no calibration set: the scale follows the activations."""
    x1 = torch.randn(8, 32, dtype=torch.float32)
    x2 = x1 * 10.0
    assert not torch.equal(int8_act_scale(x1), int8_act_scale(x2))
    assert int8_act_scale(x2).shape == (8, 1)


def test_fp16_activations_stay_finite_and_land_on_the_grid() -> None:
    """FP16 inputs are widened for the division and return FP16; the grid holds within rounding."""
    x = torch.randn(16, 32, dtype=torch.float16) * 8.0
    scale = int8_act_scale(x)
    x_hat = act_quant_int8(x)
    assert x_hat.dtype == torch.float16
    assert bool(torch.isfinite(x_hat).all())
    # s * q is not representable in FP16, so the caller MUST pass a documented tolerance.
    assert_int8_act_invariant(x_hat.float(), scale, tol=0.1)


# --------------------------------------------------------------------------------------------
# 5. Scale guard A4
# --------------------------------------------------------------------------------------------


def test_scale_guard_on_all_zero_tensors() -> None:
    """Check 5: an all-zero tensor yields a finite positive scale and an all-zero output."""
    zeros_w = torch.zeros(8, 16, dtype=torch.float32)
    alpha = ternary_scale(zeros_w)
    assert alpha.item() > 0.0 and bool(torch.isfinite(alpha))
    assert_scales_finite_positive(alpha)
    w_ste = ternary_ste(zeros_w)
    assert bool(torch.isfinite(w_ste).all())
    assert torch.equal(w_ste, zeros_w)

    weight_scale = int8_weight_scale(zeros_w)
    assert weight_scale.shape == (8, 1)
    assert bool((weight_scale > 0).all())
    assert_scales_finite_positive(weight_scale)
    w_hat = int8_weight_ste(zeros_w)
    assert bool(torch.isfinite(w_hat).all())
    assert torch.equal(w_hat, zeros_w)
    assert_int8_weight_invariant(w_hat, weight_scale)

    zeros_x = torch.zeros(4, 16, dtype=torch.float32)
    act_scale = int8_act_scale(zeros_x)
    assert bool((act_scale > 0).all())
    assert_scales_finite_positive(act_scale)
    x_hat = act_quant_int8(zeros_x)
    assert bool(torch.isfinite(x_hat).all())
    assert torch.equal(x_hat, zeros_x)
    assert_int8_act_invariant(x_hat, act_scale)


def test_scale_guard_rejects_non_finite_and_non_positive_scales() -> None:
    """A4 must raise for a zero, negative or non-finite scale."""
    with pytest.raises(AssertionError, match="A4"):
        assert_scales_finite_positive(torch.zeros(4))
    with pytest.raises(AssertionError, match="A4"):
        assert_scales_finite_positive(torch.tensor([-1.0, 2.0]))
    with pytest.raises(AssertionError, match="A4"):
        assert_scales_finite_positive(torch.tensor([1.0, float("inf")]))


def test_zero_weight_layer_forward_is_finite() -> None:
    """A dead layer must not produce NaN: the epsilon floor keeps the scale usable."""
    layer = BitLinear(16, 8)
    with torch.no_grad():
        layer.weight.zero_()
    out = layer(torch.randn(4, 16))
    assert bool(torch.isfinite(out).all())
    assert torch.equal(out, torch.zeros_like(out))
    assert_scales_finite_positive(layer.weight_scale())


# --------------------------------------------------------------------------------------------
# 6. STE gradient T1
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer_cls", [BitLinear, Int8Linear])
def test_ste_gradient_presence_t1(layer_cls: type[BitLinear | Int8Linear]) -> None:
    """Check 6 (T1): every latent weight receives a non-None, not-all-zero gradient."""
    layer = layer_cls(16, 8)
    x = torch.randn(6, 16, dtype=torch.float32)

    layer(x).sum().backward()

    assert layer.weight.grad is not None
    assert layer.weight.grad.shape == layer.weight.shape
    assert float(layer.weight.grad.abs().sum().item()) > 0.0


# --------------------------------------------------------------------------------------------
# 7. STE gradient T2
# --------------------------------------------------------------------------------------------


def test_ste_gradient_equality_t2_ternary() -> None:
    """Check 7 (T2): grad w.r.t. the latent weight equals grad w.r.t. the dequantized weight."""
    w = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    x = torch.randn(5, 16, dtype=torch.float32)

    loss_latent = F.linear(x, ternary_ste(w)).sum()
    (g_latent,) = torch.autograd.grad(loss_latent, w)

    w_hat = _offline_ternary_reference(w.detach()).requires_grad_(True)
    loss_dequantized = F.linear(x, w_hat).sum()
    (g_dequantized,) = torch.autograd.grad(loss_dequantized, w_hat)

    assert torch.allclose(g_latent, g_dequantized, atol=1e-6)
    assert float(g_latent.abs().sum().item()) > 0.0


def test_ste_gradient_equality_t2_int8() -> None:
    """The same T2 identity holds for the INT8 weight quantizer."""
    w = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    x = torch.randn(5, 16, dtype=torch.float32)

    loss_latent = F.linear(x, int8_weight_ste(w)).sum()
    (g_latent,) = torch.autograd.grad(loss_latent, w)

    reference, _ = _offline_int8_weight_reference(w.detach())
    w_hat = reference.requires_grad_(True)
    loss_dequantized = F.linear(x, w_hat).sum()
    (g_dequantized,) = torch.autograd.grad(loss_dequantized, w_hat)

    assert torch.allclose(g_latent, g_dequantized, atol=1e-6)


def test_activation_ste_passes_gradient_through() -> None:
    """The activation quantizer is an STE too: the input keeps its gradient."""
    x = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    act_quant_int8(x).sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.ones_like(x))


# --------------------------------------------------------------------------------------------
# 8. STE forward value T3
# --------------------------------------------------------------------------------------------


def test_ste_forward_value_t3() -> None:
    """Check 8 (T3): the fake-quant forward equals the offline quantize-dequantize reference."""
    layer = BitLinear(16, 8)
    x = torch.randn(4, 16, dtype=torch.float32)

    x_q = act_quant_int8(x)
    expected = F.linear(x_q, layer.dequantized_weight())
    actual = F.linear(x_q, ternary_ste(layer.weight))

    assert torch.equal(actual, expected), "T3 catches a quantizer that was accidentally bypassed"
    assert torch.equal(layer(x), expected)


def test_layers_quantize_their_input_activations() -> None:
    """The forward MUST quantize the input; a bypass would be the T3 failure mode."""
    layer = Int8Linear(16, 8)
    x = torch.randn(4, 16, dtype=torch.float32)
    unquantized = F.linear(x, int8_weight_ste(layer.weight))
    assert not torch.equal(layer(x), unquantized)


# --------------------------------------------------------------------------------------------
# 9. No bias
# --------------------------------------------------------------------------------------------


def test_bias_is_rejected() -> None:
    """Check 9: ``bias=True`` raises ``ValueError`` because MoMQGE disables biases."""
    with pytest.raises(ValueError, match="bias"):
        BitLinear(4, 8, bias=True)
    with pytest.raises(ValueError, match="bias"):
        Int8Linear(4, 8, bias=True)

    assert BitLinear(4, 8).bias is None
    assert Int8Linear(4, 8).bias is None
    assert BitLinear(4, 8).weight.shape == (8, 4)


# --------------------------------------------------------------------------------------------
# 10. QuantEmbedding
# --------------------------------------------------------------------------------------------


def test_quant_embedding_shapes_and_invariants() -> None:
    """Check 10a: per-row scale is [V, 1], the output shape matches, and A2 holds on the table."""
    emb = QuantEmbedding(64, 16)
    ids = torch.tensor([[1, 2, 3], [2, 5, 1]], dtype=torch.long)

    assert emb.weight_scale().shape == (64, 1)
    out = emb(ids)
    assert out.shape == (2, 3, 16)

    assert_int8_weight_invariant(emb.dequantized_weight(), emb.weight_scale())
    assert_scales_finite_positive(emb.weight_scale())

    # Quantized at lookup: every gathered row equals the corresponding dequantized table row.
    table = emb.dequantized_weight()
    for position in range(ids.shape[0]):
        for column in range(ids.shape[1]):
            token = int(ids[position, column].item())
            assert torch.equal(out[position, column], table[token])


def test_quant_embedding_gradients_are_sparse() -> None:
    """Check 10b: gradients flow to ``weight`` and only the rows present in ``input_ids`` move."""
    emb = QuantEmbedding(64, 16)
    ids = torch.tensor([[1, 2, 3], [2, 5, 1]], dtype=torch.long)

    emb(ids).sum().backward()

    grad = emb.weight.grad
    assert grad is not None
    assert grad.shape == (64, 16)
    present = torch.unique(ids)
    rows_with_gradient = grad.abs().sum(dim=1) > 0
    assert bool(rows_with_gradient[present].all())
    untouched = torch.ones(64, dtype=torch.bool)
    untouched[present] = False
    assert not bool(rows_with_gradient[untouched].any())


def test_quant_embedding_weight_is_the_latent_master_weight() -> None:
    """``weight`` is an FP32 Parameter stored under the usual ``state_dict`` key."""
    emb = QuantEmbedding(32, 8)
    assert isinstance(emb.weight, torch.nn.Parameter)
    assert emb.weight.dtype == torch.float32
    assert list(emb.state_dict().keys()) == ["weight"]
    assert emb.precision == "int8"
    assert not torch.equal(emb.weight, emb.dequantized_weight())


def test_quant_embedding_padding_row_is_zero_and_guarded() -> None:
    """The padding row is zeroed, its scale falls back to the epsilon floor, and it gets no grad."""
    emb = QuantEmbedding(32, 8, padding_idx=0)
    assert torch.equal(emb.weight[0], torch.zeros(8))
    scale = emb.weight_scale()
    assert bool((scale > 0).all())
    assert_scales_finite_positive(scale)

    emb(torch.tensor([0, 1, 2], dtype=torch.long)).sum().backward()
    assert emb.weight.grad is not None
    assert torch.equal(emb.weight.grad[0], torch.zeros(8))


# --------------------------------------------------------------------------------------------
# 11. Precision metadata
# --------------------------------------------------------------------------------------------


def test_precision_metadata() -> None:
    """Check 11: a dispatcher can read the precision without branching on the class."""
    assert BitLinear(4, 8).precision == "ternary"
    assert Int8Linear(4, 8).precision == "int8"
    assert QuantEmbedding(8, 4).precision == "int8"


# --------------------------------------------------------------------------------------------
# 12. Latent weight preserved
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer_cls", [BitLinear, Int8Linear])
def test_latent_weight_survives_an_optimizer_step(layer_cls: type[BitLinear | Int8Linear]) -> None:
    """Check 12: after a step the weight is still FP32 and has moved; the invariants still hold."""
    layer = layer_cls(16, 8)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.05)
    before = layer.weight.detach().clone()

    loss = layer(torch.randn(4, 16)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert layer.weight.dtype == torch.float32
    assert not torch.equal(before, layer.weight), "the optimizer must move the latent weight"

    w_hat = layer.dequantized_weight()
    scale = layer.weight_scale()
    assert_scales_finite_positive(scale)
    if isinstance(layer, BitLinear):
        assert_ternary_invariant(w_hat, scale)
    else:
        assert_int8_weight_invariant(w_hat, scale)
        assert_int8_full_range(w_hat, scale)


# --------------------------------------------------------------------------------------------
# 13. Quantization error magnitudes
# --------------------------------------------------------------------------------------------


def test_quantization_error_magnitudes() -> None:
    """Check 13: INT8 error is far smaller than ternary error (ratio > 20), docs/04 §11."""
    w = torch.randn(512, 256, dtype=torch.float32) * 0.02

    int8_error = quantization_error(w, int8_weight_ste(w))
    ternary_error = quantization_error(w, ternary_ste(w))

    assert int8_error.dim() == 0 and ternary_error.dim() == 0
    assert float(ternary_error.item()) / float(int8_error.item()) > 20.0


# --------------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------------


def test_telemetry_helpers() -> None:
    """The quantization telemetry of docs/03 §11.1 is available and sane."""
    w = torch.randn(64, 32, dtype=torch.float32) * 0.02
    alpha = ternary_scale(w)
    w_hat = ternary_ste(w)

    zero_fraction = ternary_zero_fraction(w_hat, alpha)
    assert zero_fraction.dim() == 0
    assert 0.0 <= float(zero_fraction.item()) <= 1.0
    assert float(zero_fraction.item()) == pytest.approx(
        ternary_symbol_histogram(w_hat, alpha)["zero"], abs=1e-6
    )

    stats = int8_scale_stats(int8_weight_scale(w))
    assert set(stats) == {"min", "mean", "max"}
    assert float(stats["min"].item()) <= float(stats["mean"].item()) <= float(stats["max"].item())

    norm = latent_weight_norm(w)
    assert norm.dim() == 0
    assert float(norm.item()) == pytest.approx(float(w.norm().item()), rel=1e-6)


class _TinyMoE(Module):
    """Two ternary experts and one INT8 expert, enough to exercise the step-0 health report."""

    def __init__(self) -> None:
        super().__init__()
        self.ternary_a = BitLinear(16, 8)
        self.ternary_b = BitLinear(16, 8)
        self.precise = Int8Linear(16, 8)

    def forward(self, x: Tensor) -> Tensor:
        """Return the sum of the three expert outputs."""
        return self.ternary_a(x) + self.ternary_b(x) + self.precise(x)


def test_step0_ternary_health() -> None:
    """The step-0 assertion: a Gaussian-init ternary tensor is healthy, an all-zero one is not.

    ``docs/03`` §10.1 and ``docs/04`` §14 require this at step 0.
    """
    model = _TinyMoE()
    report = step0_ternary_health(model)

    assert set(report) == {"ternary_a", "ternary_b"}
    for entry in report.values():
        assert entry["healthy"] is True
        assert sum(entry["histogram"].values()) == pytest.approx(1.0, abs=1e-6)
        assert entry["expected_nonzero_fraction"] == pytest.approx(0.69)
        assert entry["nonzero_fraction"] == pytest.approx(
            entry["histogram"]["neg"] + entry["histogram"]["pos"]
        )

    with torch.no_grad():
        model.ternary_b.weight.zero_()
    dead = step0_ternary_health(model)["ternary_b"]
    assert dead["healthy"] is False
    assert dead["nonzero_fraction"] == 0.0

    # The healthy tensors must also survive a real forward pass.
    out = model(torch.randn(4, 16))
    assert out.shape == (4, 8)
    assert bool(torch.isfinite(out).all())


# --------------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------------


def test_quantizers_reject_invalid_inputs() -> None:
    """Non-floating-point, empty and wrongly-shaped inputs raise instead of producing garbage."""
    with pytest.raises(TypeError):
        ternary_scale(torch.ones(4, 4, dtype=torch.int32))
    with pytest.raises(ValueError):
        ternary_scale(torch.empty(0))
    with pytest.raises(ValueError):
        int8_weight_scale(torch.randn(8))
    with pytest.raises(TypeError):
        act_quant_int8(torch.ones(4, 4, dtype=torch.int64))


def test_check_all_invariants_rejects_unknown_precision() -> None:
    """The convenience wrapper refuses a precision it cannot dispatch on."""
    w_hat = ternary_ste(torch.randn(8, 8) * 0.02)
    with pytest.raises(ValueError, match="unknown precision"):
        check_all_invariants(w_hat, ternary_scale(torch.randn(8, 8) * 0.02), "fp16")
