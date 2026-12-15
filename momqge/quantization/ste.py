"""Fake-quantization operators with straight-through estimators (STE).

This module implements the exact MoMQGE quantizers of ``docs/04`` §8 (manuscript §5.1 and §5.2) and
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
    "PRECISION_CHOICES",
    "PRECISION_COSTS_PHYSICAL",
    "PRECISION_COSTS_THEORETICAL",
    "UNIFORM_GRIDS",
    "act_quant_int8",
    "int8_act_scale",
    "int8_weight_scale",
    "int8_weight_ste",
    "precision_branches",
    "precision_mixture",
    "ternary_scale",
    "ternary_ste",
    "uniform_weight_scale",
    "uniform_weight_ste",
]

# Floating-point dtypes whose quantizer arithmetic MUST be widened to FP32 before dividing by the
# scale (see :func:`_work`).
_REDUCED_PRECISION_FLOATS: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)

# ---------------------------------------------------------------------------
# v2 (MoMQGE-LP): the four learned-precision levels and their cost conventions
# ---------------------------------------------------------------------------

PRECISION_CHOICES: tuple[str, ...] = ("ternary", "int2", "int4", "int8")
"""The precision levels the controller selects over, in canonical branch order.

The order is load-bearing: ``alpha`` is ``[E, 4]``, :func:`precision_branches` stacks in this
order, and the checkpoint records ``selected_bits`` against it. Changing it silently reinterprets
every trained controller.
"""

PRECISION_COSTS_PHYSICAL: tuple[float, ...] = (2.0, 2.0, 4.0, 8.0)
"""Bits per weight under the fixed-width packed convention (docs/04 §14.7).

Ternary costs 2 here even though it carries only ``log2(3)`` bits of information, because a packed
INT2 container holds 2 bits. This is the vector the storage/latency budget MUST use.
"""

PRECISION_COSTS_THEORETICAL: tuple[float, ...] = (1.585, 2.0, 4.0, 8.0)
"""Bits per weight under the information-theoretic convention (docs/04 §14.7).

``log2(3) ~= 1.585`` for ternary. MUST NOT be mixed with :data:`PRECISION_COSTS_PHYSICAL` inside one
number: docs/04 §14.7 forbids it, and docs/03 §14.5's worked example is the counter-case.
"""

UNIFORM_GRIDS: dict[str, tuple[int, int]] = {
    "int2": (-2, 1),
    "int4": (-8, 7),
    "int8": (-127, 127),
}
"""Signed ``[qmin, qmax]`` grids of the uniform branches (docs/04 §14.3, convention B).

The grid is asymmetric on purpose: a ``b``-bit two's-complement range is
``[-2**(b-1), 2**(b-1) - 1]``, so int2 is ``(-2, 1)`` and int4 is ``(-8, 7)``. The naive
``qmax = 2**(b-1) - 1`` symmetric convention would make int2 ``(-1, 1)``, a three-symbol set that
is numerically the ternary operator -- the exact silent degradation docs/04 §14.3 warns about.
"""


def _symmetric_divisor(qmin: int, qmax: int) -> float:
    """Return the scale divisor of the uniform grid ``[qmin, qmax]``.

    ``max(abs(qmin), abs(qmax))`` -- the largest representable magnitude, so the scale maps that
    magnitude onto exactly one grid step and neither half of the grid is wasted.

    Args:
        qmin: Lower clipping bound of the grid.
        qmax: Upper clipping bound of the grid.

    Returns:
        The divisor as a float: ``2.0`` for int2, ``8.0`` for int4, ``127.0`` for int8.

    Raises:
        ValueError: If the grid is not a signed range containing zero.
    """
    if qmin > 0 or qmax < 0:
        raise ValueError(f"the uniform grid MUST contain zero, got [{qmin}, {qmax}]")
    return float(max(abs(qmin), abs(qmax)))


# The INT8 grid divisor fixed by the spec: both INT8 scales are ``max(|.|) / 127``. Derived from the
# one rule instead of written as a literal, so int2/int4/int8 share a definition and int8 keeps its
# v1 value exactly -- ``_symmetric_divisor(-127, 127) == 127.0`` is asserted in
# ``tests/test_quantization.py``, which is what preserves the byte-identical INT8 operator.
_INT8_SCALE_DIVISOR: float = _symmetric_divisor(*UNIFORM_GRIDS["int8"])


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
    activation scale -- MoMQGE is QAT, not PTQ.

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


# ---------------------------------------------------------------------------
# v2 (MoMQGE-LP): the uniform branches and the learned-precision mixture
# ---------------------------------------------------------------------------


def uniform_weight_scale(w: Tensor, qmin: int, qmax: int, eps: float = 1e-8) -> Tensor:
    """Compute the per-output-channel scale of the uniform grid ``[qmin, qmax]``.

    ``s_j = max(max_i |W[j, i]|, eps) / max(|qmin|, |qmax|)``. This is :func:`int8_weight_scale`
    generalized over the grid, and it deliberately keeps the **per-output-channel** reduction
    (``dim=1``) so the property docs/04 §14.1 requires of every learned precision holds by
    construction: one scale per row of ``W``, never one scale per tensor or per token.

    Args:
        w: Latent weight tensor ``[out, in]``.
        qmin: Lower clipping bound of the grid.
        qmax: Upper clipping bound of the grid.
        eps: Lower floor of the per-row maximum, guarding against a zero scale (invariant A4).

    Returns:
        A detached ``[out, 1]`` tensor holding one scale per output channel.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty, has fewer than two dimensions, or the grid excludes zero.
    """
    _check_float(w, "w")
    if w.ndim < 2:
        raise ValueError(
            f"uniform_weight_scale expects a [out_features, in_features] weight (at least 2-D), "
            f"got shape {tuple(w.shape)}"
        )
    divisor = _symmetric_divisor(qmin, qmax)
    work = _work(w)
    with torch.no_grad():
        return work.abs().amax(dim=1, keepdim=True).clamp(min=eps) / divisor


def _dequantized_uniform(w: Tensor, qmin: int, qmax: int, eps: float = 1e-8) -> Tensor:
    """Return the uniform quantize-then-dequantize value of ``w`` without the STE trick.

    Args:
        w: Latent weight tensor ``[out, in]``.
        qmin: Lower clipping bound of the grid.
        qmax: Upper clipping bound of the grid.
        eps: Lower floor of the per-row maximum.

    Returns:
        ``s_j * clip(round(w[j, i] / s_j), qmin, qmax)`` in the work dtype, detached.
    """
    scale = uniform_weight_scale(w, qmin, qmax, eps)
    return _quantize_dequantize(w, scale, qmin, qmax)


def uniform_weight_ste(w: Tensor, qmin: int, qmax: int, eps: float = 1e-8) -> Tensor:
    """Fake-quantize ``w`` to the uniform grid ``[qmin, qmax]`` per output channel, with an STE.

    Args:
        w: Latent weight tensor ``[out, in]``.
        qmin: Lower clipping bound of the grid.
        qmax: Upper clipping bound of the grid.
        eps: Lower floor of the per-row maximum.

    Returns:
        A tensor with the shape and dtype of ``w`` whose forward value is the grid value and whose
        gradient w.r.t. ``w`` is the identity.
    """
    w_hat = _dequantized_uniform(w, qmin, qmax, eps)
    return _straight_through(w, w_hat).to(w.dtype)


def precision_branches(w: Tensor, *, ternary_eps: float = 1e-5, uniform_eps: float = 1e-8) -> Tensor:
    """Return all four dequantized weight tables of ``w``, stacked as ``[4, out, in]`` FP32.

    Branch order is :data:`PRECISION_CHOICES`: ``ternary``, ``int2``, ``int4``, ``int8``.

    Ternary is computed by its **own** operator, not routed through the uniform path. It is
    per-*tensor* with an abs-mean scale and the symbol set ``{-1, 0, +1}``, whereas int2 is
    per-*output-channel* with an abs-max scale over ``{-2, -1, 0, 1}``. docs/05 §13.8 states
    explicitly that the two MUST NOT share a kernel even though both sit in a 2-bit container, and
    conflating them is the single most likely way to lose the v1 byte-identity guarantee.

    The single ``abs()`` reduction is shared between the per-tensor mean and the per-row amax, so
    producing four tables costs little more than producing one. Each table is bit-identical to the
    corresponding ``_dequantized_*`` helper called on the same input.

    Args:
        w: Latent weight tensor ``[out, in]``.
        ternary_eps: Abs-mean floor of the ternary scale.
        uniform_eps: Per-row floor of the uniform scales.

    Returns:
        A detached FP32 ``[4, out, in]`` tensor.

    Raises:
        TypeError: If ``w`` is not a floating-point tensor.
        ValueError: If ``w`` is empty or has fewer than two dimensions.
    """
    _check_float(w, "w")
    if w.ndim < 2:
        raise ValueError(f"precision_branches expects a 2-D weight, got shape {tuple(w.shape)}")
    work = _work(w)
    with torch.no_grad():
        magnitude = work.abs()
        branches: list[Tensor] = []

        # Branch 0: ternary, per-tensor abs-mean scale (docs/04 §8.1).
        ternary = magnitude.mean().clamp(min=ternary_eps)
        branches.append(ternary * torch.round(work / ternary).clamp(-1, 1))

        # Branches 1-3: uniform, per-output-channel abs-max scale (docs/04 §14.3).
        row_maximum = magnitude.amax(dim=1, keepdim=True)
        for name in ("int2", "int4", "int8"):
            qmin, qmax = UNIFORM_GRIDS[name]
            scale = row_maximum.clamp(min=uniform_eps) / _symmetric_divisor(qmin, qmax)
            branches.append(scale * torch.round(work / scale).clamp(qmin, qmax))

        return torch.stack(branches, dim=0).float()


class _PrecisionMixture(torch.autograd.Function):
    """Contract the four dequantized tables with the controller's probabilities.

    A custom :class:`~torch.autograd.Function` is required, not an optimization. The naive
    ``sum_b p_b * Q_b`` written with autograd tensors must **save** ``Q`` for the backward pass,
    because ``d out / d p_b`` is ``Q_b`` itself. That is ``4 * out * in * 4`` bytes per matrix:
    at the reference geometry (``4 x 131,072`` FP32) times 120 expert matrices it adds
    ~251 MB of saved activations on top of ~63 MB of master weights -- a ~3x blow-up of the
    training footprint. v1 pays nothing here because :func:`_quantize_dequantize` already runs
    under ``no_grad``.

    Saving only ``(latent, probs)`` and **recomputing** ``Q`` in :meth:`backward` returns memory to
    v1 levels at the cost of one extra quantization pass per step (~3%).

    The gradient structure is the whole point of v2 and the trap that makes it easy to break:

    * ``grad_latent = g * probs.sum()`` -- the STE: the latent master weight receives the gradient
      of the *mixture*, scaled by the total probability mass (1.0 for a softmax row).
    * ``grad_probs[b] = <g, Q_b>`` -- this is the ONLY route into ``alpha``. Wrapping the finished
      mixture in one outer :func:`_straight_through` instead would ``detach`` the ``p_b`` products
      and **zero the gradient into the controller**, so precision would never learn while every
      loss curve still looked healthy (docs/04 §14.5).
    """

    @staticmethod
    def forward(
        ctx: object, latent: Tensor, probs: Tensor, ternary_eps: float, uniform_eps: float
    ) -> Tensor:
        """Compute ``sum_b probs[b] * Q_b`` in FP32.

        Args:
            ctx: Autograd context.
            latent: The FP32 latent master weight ``[out, in]``.
            probs: The controller's probability row ``[4]``, expected to sum to 1.
            ternary_eps: Abs-mean floor of the ternary scale.
            uniform_eps: Per-row floor of the uniform scales.

        Returns:
            The effective FP32 weight ``[out, in]``.
        """
        tables = precision_branches(
            latent, ternary_eps=ternary_eps, uniform_eps=uniform_eps
        )
        ctx.save_for_backward(latent, probs)  # type: ignore[attr-defined]
        ctx.ternary_eps = ternary_eps  # type: ignore[attr-defined]
        ctx.uniform_eps = uniform_eps  # type: ignore[attr-defined]
        # Measured on CPU/FP32, this exact form is bit-identical (``torch.equal``) to both a naive
        # per-branch accumulation loop and the collapsed STE sum. It is NOT identical to
        # ``probs @ Q.reshape(4, -1)`` or ``einsum('b,bij->ij')`` -- both differ by ~4e-9 because
        # their reduction trees differ -- even though einsum is the faster of the two. Correctness
        # gates speed here, so neither is used (invariant B7).
        return (probs.reshape(-1, 1, 1) * tables).sum(dim=0)

    @staticmethod
    def backward(ctx: object, grad_output: Tensor) -> tuple[Tensor, Tensor, None, None]:
        """Recompute the tables and return the STE gradient plus the gradient into ``alpha``.

        Args:
            ctx: Autograd context holding ``(latent, probs)``.
            grad_output: ``d L / d mixture``, ``[out, in]``.

        Returns:
            ``(grad_latent, grad_probs, None, None)``.
        """
        latent, probs = ctx.saved_tensors  # type: ignore[attr-defined]
        tables = precision_branches(
            latent, ternary_eps=ctx.ternary_eps, uniform_eps=ctx.uniform_eps  # type: ignore[attr-defined]
        )
        # The STE derivative of ``sum_b p_b * Q_b(W)`` w.r.t. ``W`` is ``sum_b p_b * I``, i.e. a
        # single scalar times the upstream gradient. Measured: ``grad_probs`` agrees with a naive
        # per-branch reference loop BIT FOR BIT, but ``grad_latent`` cannot -- the loop accumulates
        # four separate ``p_b * g`` products, which differs from ``g * sum(p)`` by floating-point
        # reassociation (~2e-7 at FP32). This closed form is the exact derivative, so the reference
        # is the one that drifts, not this.
        grad_latent = grad_output * probs.sum()
        grad_probs = torch.stack(
            [(grad_output * tables[b]).sum() for b in range(tables.size(0))]
        )
        return grad_latent, grad_probs, None, None


def precision_mixture(
    latent: Tensor,
    probs: Tensor,
    *,
    ternary_eps: float = 1e-5,
    uniform_eps: float = 1e-8,
) -> Tensor:
    """Blend the four fake-quantized views of ``latent`` with the controller's probabilities.

    Implements the effective weight of docs/04 §14.5::

        W_eff = sum_b P(b | e) * Q_b(W)

    where every ``Q_b`` is an STE branch of the *same* latent FP32 master weight. The result is a
    dense FP32 tensor that lies in no single level set -- which is why the invariant checks MUST
    run on the detached per-branch tables (see :func:`precision_branches`), never on ``W_eff``,
    except in hard mode where the mixture collapses to one branch (invariant B7).

    Args:
        latent: The FP32 latent master weight ``[out, in]``.
        probs: The precision distribution ``[4]`` for one expert. A softmax row, so it sums to 1.
        ternary_eps: Abs-mean floor of the ternary scale.
        uniform_eps: Per-row floor of the uniform scales.

    Returns:
        The ``[out, in]`` FP32 effective weight, differentiable into both ``latent`` and ``probs``.

    Raises:
        TypeError: If ``latent`` is not a floating-point tensor.
        ValueError: If ``probs`` does not hold exactly :data:`PRECISION_CHOICES` entries.
    """
    _check_float(latent, "latent")
    if probs.numel() != len(PRECISION_CHOICES):
        raise ValueError(
            f"probs MUST hold one entry per precision {PRECISION_CHOICES}, got {probs.numel()}"
        )
    if not probs.is_floating_point():
        raise TypeError(f"probs MUST be floating point, got {probs.dtype}")
    return _PrecisionMixture.apply(  # type: ignore[return-value]
        latent, probs.float(), float(ternary_eps), float(uniform_eps)
    )

