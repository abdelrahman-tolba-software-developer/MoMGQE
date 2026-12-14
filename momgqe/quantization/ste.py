"""Fake-quantization operators with straight-through estimators (STE).

This module implements the exact MoMGQE quantizers of ``docs/04`` §8 (manuscript §5.1 and §5.2) and
the reference snippets of the design notes (Steps 3-4):

* :func:`ternary_ste` -- per-TENSOR, **abs-mean** ternary weights in ``{-1, 0, +1} * alpha``.
* :func:`int8_weight_ste` -- per-OUTPUT-CHANNEL symmetric INT8 weights in ``[-127, 127]``.
* :func:`act_quant_int8` -- per-TOKEN symmetric INT8 activations in ``[-128, 127]``.

**Fake quantization provides no memory reduction and no speedup.** The latent FP32 master weights
stay resident, every quantized value is reconstructed on each forward pass, and the matmuls still
run on floating-point units (``docs/04`` §7.1). Anything measured with these operators is a
*quality* measurement; a memory or latency claim requires a packed representation plus kernels that
consume it.

Rounding mode: ``torch.round`` (round-half-to-even, banker's rounding) everywhere, as ``docs/04``
§6.4 requires the mode to be recorded and kept identical across precision variants.

Bit accounting: a ternary symbol carries ``log2(3) ~= 1.585`` bits under the information-theoretic
convention and occupies 2 bits under the physical packed (INT2) convention. The two conventions MUST
NOT be mixed in one number, and neither is realised here -- no packed representation is produced.

Every scale is floored with ``clamp(min=eps)`` so that no scale is zero or non-finite (invariant A4,
``docs/04`` §8.5).
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "act_quant_int8",
    "int8_act_scale",
    "int8_weight_scale",
    "int8_weight_ste",
    "ternary_scale",
    "ternary_ste",
]

# Floating-point dtypes whose quantizer arithmetic MUST be widened to FP32 before dividing by the
# scale (see :func:`_work`).
_REDUCED_PRECISION_FLOATS: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)

# The INT8 grid divisor fixed by the spec: both INT8 scales are ``max(|.|) / 127``.
_INT8_SCALE_DIVISOR: float = 127.0


def _check_float(t: Tensor, name: str) -> None:
    """Validate that ``t`` is a non-empty floating-point tensor.

    Args:
        t: Candidate input tensor.
        name: Name used in the error message.

    Raises:
        TypeError: If ``t`` is not a tensor or is not floating point.
        ValueError: If ``t`` has no elements, in which case no scale can be derived.
    """
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} MUST be a torch.Tensor, got {type(t).__name__}")
    if not t.is_floating_point():
        raise TypeError(f"{name} MUST be a floating-point tensor, got dtype {t.dtype}")
    if t.numel() == 0:
        raise ValueError(f"{name} MUST be non-empty: no scale can be derived from an empty tensor")


def _work(t: Tensor) -> Tensor:
    """Return ``t`` in the dtype the quantizer arithmetic runs in.

    FP16 and BF16 inputs are widened to FP32. The division ``t / scale`` overflows in FP16 whenever
    the magnitude of ``t`` exceeds ``65504 * scale`` -- which happens for a row whose scale has
    collapsed to the epsilon floor -- and an overflowed quotient would round to ``inf`` and then
    clip to a wrong, silently saturated integer instead of the correct clipped value. Widening the
    reduction (``abs().mean()``, ``abs().amax()``) to FP32 additionally avoids accumulation
    overflow in the scale itself.

    Args:
        t: Floating-point input tensor.

    Returns:
        ``t`` itself when it is already FP32/FP64, otherwise an FP32 copy.
    """
    if t.dtype in _REDUCED_PRECISION_FLOATS:
        return t.float()
    return t


def _quantize_dequantize(t: Tensor, scale: Tensor, qmin: int, qmax: int) -> Tensor:
    """Quantize then dequantize ``t`` with ``scale``, without building an autograd graph.

    The returned tensor is exactly ``scale * clip(round(t / scale), qmin, qmax)``, computed in the
    work dtype (FP32 for reduced-precision inputs). It is the value a real quantized kernel would
    produce, so it is the value the forward pass MUST consume.

    Args:
        t: Floating-point input tensor.
        scale: Broadcastable positive scale, already in the work dtype.
        qmin: Lower clipping bound of the integer grid.
        qmax: Upper clipping bound of the integer grid.

    Returns:
        The quantize-then-dequantize tensor, detached from the autograd graph.
    """
    work = _work(t)
    with torch.no_grad():
        # torch.round is round-half-to-even (docs/04 §6.4).
        codes = torch.round(work / scale).clamp(qmin, qmax)
        return scale * codes


def _straight_through(latent: Tensor, quantized: Tensor) -> Tensor:
    """Apply the straight-through estimator of ``docs/04`` §7.3.

    Algebraically this is ``W_ste = W + stop_gradient(W_hat - W)``. It is evaluated here as
    ``W_hat.detach() + (W - W.detach())`` because the literal form is **not** bit-exact in floating
    point: ``W + (W_hat - W)`` rounds the difference first, so the forward value can differ from
    ``W_hat`` by one ULP. That drift would break the exact invariants A1/A2 and the exact forward
    equality test T3. The rearrangement has the same derivative (``dW_ste/dW = 1``, no gradient
    through ``W_hat``) and returns ``W_hat`` bit-for-bit, because ``W - W.detach()`` is exactly zero
    in the forward pass.

    Args:
        latent: The latent (master) tensor the optimizer updates.
        quantized: The quantize-then-dequantize tensor of the same shape.

    Returns:
        A tensor whose forward value equals ``quantized`` and whose gradient w.r.t. ``latent`` is
        the identity. Its dtype is the promoted dtype of the two inputs.
    """
    return quantized.detach() + (latent - latent.detach())


def _dequantized_ternary(w: Tensor, eps: float = 1e-5) -> Tensor:
    """Return the ternary quantize-then-dequantize value of ``w`` without the STE trick.

    Args:
        w: Latent weight tensor of any shape.
        eps: Lower floor of the abs-mean scale.

    Returns:
        ``alpha * clip(round(w / alpha), -1, 1)`` in the work dtype, detached.
    """
    scale = ternary_scale(w, eps)
    return _quantize_dequantize(w, scale, -1, 1)


def _dequantized_int8_weight(
    w: Tensor,
    eps: float = 1e-8,
    qmin: int = -127,
    qmax: int = 127,
) -> Tensor:
    """Return the per-output-channel INT8 quantize-then-dequantize value of ``w``.

    Args:
        w: Latent weight tensor ``[out, in]``.
        eps: Lower floor of the per-row scale.
        qmin: Lower clipping bound of the integer grid.
        qmax: Upper clipping bound of the integer grid.

    Returns:
        ``s_j * clip(round(w[j, i] / s_j), qmin, qmax)`` in the work dtype, detached.
    """
    scale = int8_weight_scale(w, eps)
    return _quantize_dequantize(w, scale, qmin, qmax)


def ternary_scale(w: Tensor, eps: float = 1e-5) -> Tensor:
    """Compute the per-tensor abs-mean ternary scale ``alpha``.

    ``alpha = max(mean(|W|), eps)`` -- ONE scalar for the whole tensor (``docs/04`` §8.1). The
    abs-mean rule is the single most important detail of the ternary operator: an abs-max scale
    would make ``round(W / alpha)`` equal to zero for every weight except the largest, producing a
    catastrophic all-zero tensor.

    Args:
        w: Latent weight tensor of any shape, FP32 in the reference design.
        eps: Lower floor of the scale, guarding against a zero or non-finite scale (invariant A4).

    Returns:
        A 0-dim tensor holding ``alpha``, detached from the autograd graph.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty.
    """
    _check_float(w, "w")
    work = _work(w)
    with torch.no_grad():
        return work.abs().mean().clamp(min=eps)


def ternary_ste(w: Tensor, eps: float = 1e-5) -> Tensor:
    """Fake-quantize ``w`` to ``{-1, 0, +1} * alpha`` with a straight-through estimator.

    Implements ``docs/04`` §8.1::

        alpha = max(mean(|W|), eps)                 # per-tensor, abs-mean
        q     = clip(round(W / alpha), -1, +1)      # exactly in {-1, 0, +1}
        W_hat = alpha * q
        W_ste = W + stop_gradient(W_hat - W)

    Rounding is ``torch.round`` (round-half-to-even). The decision boundary sits at
    ``|W| = 0.5 * alpha``; for a zero-mean Gaussian init about 69% of the weights become ``+-1`` and
    about 31% become ``0`` (``docs/04`` §8.1).

    Args:
        w: Latent weight tensor of any shape, FP32 in the reference design.
        eps: Lower floor of the abs-mean scale.

    Returns:
        A tensor with the same shape and dtype as ``w``. Its forward value is exactly
        ``alpha * q``; its gradient w.r.t. ``w`` is the identity, so the latent weight receives
        ``dL/dW_hat`` unchanged. No memory is saved and nothing is accelerated.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty.
    """
    scale = ternary_scale(w, eps)
    w_hat = _quantize_dequantize(w, scale, -1, 1)
    return _straight_through(w, w_hat).to(w.dtype)


def int8_weight_scale(w: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute the per-output-channel symmetric INT8 weight scale.

    ``s_j = max(max_i |W[j, i]|, eps) / 127`` -- one scale per ROW of ``W`` (``docs/04`` §8.2).
    ``W`` is expected to be ``[out_features, in_features]``, so the reduction is over ``dim=1``.

    Args:
        w: Latent weight tensor ``[out, in]`` (at least 2-D; ``dim=1`` is the input-feature axis).
        eps: Lower floor of the per-row maximum, guarding against a zero or non-finite scale
            (invariant A4).

    Returns:
        A detached ``[out, 1]`` tensor holding one scale per output channel.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty or has fewer than two dimensions.
    """
    _check_float(w, "w")
    if w.ndim < 2:
        raise ValueError(
            "int8_weight_scale expects a [out_features, in_features] weight (at least 2-D), got "
            f"shape {tuple(w.shape)}"
        )
    work = _work(w)
    with torch.no_grad():
        return work.abs().amax(dim=1, keepdim=True).clamp(min=eps) / _INT8_SCALE_DIVISOR


def int8_weight_ste(
    w: Tensor,
    eps: float = 1e-8,
    qmin: int = -127,
    qmax: int = 127,
) -> Tensor:
    """Fake-quantize ``w`` to symmetric INT8 per output channel, with an STE.

    Implements ``docs/04`` §8.2::

        s_j       = max(max_i |W[j, i]|, eps) / 127      # one scale per ROW of W
        q[j, i]   = clip(round(W[j, i] / s_j), -127, +127)
        W_hat     = s_j * q[j, i]
        W_ste     = W + stop_gradient(W_hat - W)

    ``W`` is expected to be ``[out_features, in_features]``. Rounding is ``torch.round``
    (round-half-to-even). The scale always divides by 127 as the spec fixes it; ``qmin``/``qmax``
    only change the clipping bounds.

    Args:
        w: Latent weight tensor ``[out, in]``.
        eps: Lower floor of the per-row maximum.
        qmin: Lower clipping bound (default ``-127``; weights are symmetric about zero).
        qmax: Upper clipping bound (default ``127``).

    Returns:
        A tensor with the same shape and dtype as ``w``. Its forward value is exactly
        ``s_j * q[j, i]``; its gradient w.r.t. ``w`` is the identity. No memory is saved and nothing
        is accelerated.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty or has fewer than two dimensions.
    """
    scale = int8_weight_scale(w, eps)
    w_hat = _quantize_dequantize(w, scale, qmin, qmax)
    return _straight_through(w, w_hat).to(w.dtype)


def int8_act_scale(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute the per-token symmetric INT8 activation scale.

    ``s_n = max(max_f |X[n, f]|, eps) / 127`` -- one scale per ROW of ``X`` (``docs/04`` §8.3). The
    reduction is over ``dim=-1``, so the function works for ``[N, F]``, ``[B, T, F]`` and any other
    leading dimensions.

    This is a **dynamic** quantizer: the scale depends on the actual activation values of the
    current forward pass and is recomputed every time. There is no calibration set and no static
    activation scale -- MoMGQE is QAT, not PTQ.

    Args:
        x: Activation tensor whose last dimension is the feature axis.
        eps: Lower floor of the per-token maximum, guarding against a zero or non-finite scale
            (invariant A4).

    Returns:
        A detached tensor with the same shape as ``x`` except that the last dimension is 1, holding
        one scale per token.

    Raises:
        TypeError: If ``x`` is not a floating-point tensor.
        ValueError: If ``x`` is empty.
    """
    _check_float(x, "x")
    work = _work(x)
    with torch.no_grad():
        return work.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / _INT8_SCALE_DIVISOR


def act_quant_int8(
    x: Tensor,
    eps: float = 1e-8,
    qmin: int = -128,
    qmax: int = 127,
) -> Tensor:
    """Fake-quantize activations to symmetric INT8 per token, with an STE.

    Implements ``docs/04`` §8.3::

        s_n     = max(max_f |X[n, f]|, eps) / 127        # one scale per ROW of X
        q[n, f] = clip(round(X[n, f] / s_n), -128, +127)
        X_hat   = s_n * q[n, f]
        X_ste   = X + stop_gradient(X_hat - X)

    The deliberate asymmetry with the weight quantizer (activations ``[-128, 127]``, weights
    ``[-127, 127]``) is what the spec states and MUST NOT be "fixed" (``docs/04`` §8.2/§8.3). The
    same function is used for both the INT8 and the ternary expert layers so that precision stays
    the only difference between the two groups (``docs/01`` §8.3). Rounding is ``torch.round``
    (round-half-to-even).

    Args:
        x: Activation tensor whose last dimension is the feature axis.
        eps: Lower floor of the per-token maximum.
        qmin: Lower clipping bound (default ``-128``).
        qmax: Upper clipping bound (default ``127``).

    Returns:
        A tensor with the same shape and dtype as ``x``. Its forward value is exactly
        ``s_n * q[n, f]``; its gradient w.r.t. ``x`` is the identity. No memory is saved and nothing
        is accelerated.

    Raises:
        TypeError: If ``x`` is not a floating-point tensor.
        ValueError: If ``x`` is empty.
    """
    scale = int8_act_scale(x, eps)
    x_hat = _quantize_dequantize(x, scale, qmin, qmax)
    return _straight_through(x, x_hat).to(x.dtype)
