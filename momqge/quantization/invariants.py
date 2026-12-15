"""Runtime invariants for the MoMQGE fake quantizers (A1-A5 of ``docs/04`` §8.5).

Every function here is designed to be called **inside the training loop**, not only at construction
time: ``docs/04`` §8.5 singles out A1 -- *"the implementation must test this invariant directly
after every quantizer update"* -- and the documented failure is a silent one. A floating-point
drift bug (``W_hat`` built with one ``alpha`` and divided by a slightly different ``alpha``) turns
the "ternary" experts into 3-level-plus-noise experts without ever raising, so the check must run
on the values the forward pass actually consumed.

**Fake quantization provides no memory reduction and no speedup** (``docs/04`` §7.1): these
invariants certify the *numerical contract* of the quantizers, they say nothing about memory or
latency. Bit accounting is likewise out of scope here; a ternary symbol is ``log2(3) ~= 1.585``
bits under the information-theoretic convention and 2 bits under the physical packed (INT2)
convention, and the two MUST NOT be mixed in one number.

The assertions raise :class:`AssertionError` with a diagnostic that names the worst offending
element, so a failure can be located without re-running the model.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .ste import UNIFORM_GRIDS, _work

__all__ = [
    "assert_int2_uses_negative_tail",
    "assert_int8_act_invariant",
    "assert_int8_full_range",
    "assert_int8_weight_invariant",
    "assert_scales_finite_positive",
    "assert_ternary_invariant",
    "check_all_invariants",
    "quantization_error",
    "ternary_symbol_histogram",
]


def _ratio(t: Tensor, scale: Tensor, tag: str) -> Tensor:
    """Return ``t / scale`` after checking that both sides are usable.

    Args:
        t: Dequantized tensor (``W_hat`` or ``X_hat``).
        scale: The scale that produced ``t``.
        tag: Invariant name used in the error message.

    Returns:
        The broadcast ratio ``t / scale``.

    Raises:
        AssertionError: If ``scale`` or the ratio contains a non-finite value.
    """
    if not bool(torch.isfinite(scale).all()):
        raise AssertionError(
            f"{tag} violated: the scale contains non-finite values "
            f"(min={float(scale.min())!r}, max={float(scale.max())!r})."
        )
    ratio = t / scale
    if not bool(torch.isfinite(ratio).all()):
        raise AssertionError(
            f"{tag} violated: t / scale contains non-finite values; a zero or non-finite scale is "
            "the usual cause (see assert_scales_finite_positive)."
        )
    return ratio


def _worst(dev: Tensor) -> tuple[tuple[int, ...], float]:
    """Locate the largest entry of a deviation tensor.

    Args:
        dev: Non-negative deviation tensor.

    Returns:
        A tuple ``(index, value)`` where ``index`` is the multi-index of the largest entry (empty
        for a 0-dim tensor) and ``value`` is that entry as a Python float.
    """
    flat = dev.reshape(-1)
    position = int(torch.argmax(flat).item())
    value = float(flat[position].item())
    if dev.dim() == 0:
        return (), value
    index = torch.unravel_index(torch.tensor(position, device=dev.device), dev.shape)
    return tuple(int(i) for i in index), value


def _grid_tolerance(t: Tensor, qmin: int, qmax: int) -> float:
    """Return the largest deviation from the integer grid a correct dequantization can produce.

    ``W_hat`` is stored as ``fl(s * q)``, so dividing it by ``s`` again recovers ``q`` only up to
    the rounding of that multiply and of the division itself -- about ``1.5 * eps * |q|``. The bound
    ``2 * eps(dtype) * max(|qmin|, |qmax|)`` therefore accepts every correctly quantized tensor
    while still rejecting a scale-drift bug, whose deviation is orders of magnitude larger.

    Args:
        t: The tensor whose dtype sets the machine epsilon.
        qmin: Lower bound of the integer grid.
        qmax: Upper bound of the integer grid.

    Returns:
        The absolute tolerance, in units of the integer grid.
    """
    dtype = t.dtype if t.is_floating_point() else torch.float32
    return 2.0 * float(torch.finfo(dtype).eps) * max(abs(qmin), abs(qmax), 1)


def assert_ternary_invariant(w_hat: Tensor, scale: Tensor, tol: float = 0.0) -> None:
    """Assert invariant A1: ``W_hat / alpha`` is exactly in ``{-1, 0, +1}``.

    Two checks are run, as ``docs/04`` §8.5 specifies:

    1. ``unique(round(W_hat / alpha))`` is a subset of ``{-1, 0, +1}``;
    2. ``max |W_hat / alpha - round(W_hat / alpha)|`` is zero (or ``<= tol``).

    ``docs/04`` §8.5 warns that a floating-point drift bug -- computing ``W_hat`` as ``alpha * q``
    and then dividing by a slightly different ``alpha`` -- silently breaks the ternary contract and
    turns the "ternary" experts into 3-level-plus-noise experts. That is why the default tolerance
    is exactly zero and why this MUST be called inside the training loop, after every quantizer
    update.

    Args:
        w_hat: Dequantized ternary weight ``alpha * q``.
        scale: The 0-dim abs-mean scale ``alpha`` that produced ``w_hat``.
        tol: Maximum allowed deviation from the integer grid. The default ``0.0`` demands exactness;
            a reduced-precision ``w_hat`` (FP16/BF16) cannot satisfy it, because ``alpha * q`` is
            not representable in those formats, and the caller MUST then pass a documented
            tolerance.

    Raises:
        AssertionError: If the symbol set is wrong or an element deviates by more than ``tol``; the
            message names the worst element and its index.
    """
    ratio = _ratio(w_hat, scale, "A1")
    rounded = torch.round(ratio)
    symbols = torch.unique(rounded)
    allowed = torch.tensor([-1.0, 0.0, 1.0], dtype=symbols.dtype, device=symbols.device)
    inside = torch.isin(symbols, allowed)
    if not bool(inside.all()):
        offending = symbols[~inside].tolist()
        raise AssertionError(
            f"A1 violated: round(W_hat / alpha) leaves {{-1, 0, +1}}; offending symbols "
            f"{offending[:8]}. Dividing by an alpha other than the one used to build W_hat is the "
            "documented cause (docs/04 §8.5)."
        )
    deviation = (ratio - rounded).abs()
    index, value = _worst(deviation)
    if value > tol:
        raise AssertionError(
            f"A1 violated: max |W_hat/alpha - round(W_hat/alpha)| = {value!r} at index {index} "
            f"(W_hat={float(w_hat[index])!r}, W_hat/alpha={float(ratio[index])!r}, "
            f"round={float(rounded[index])!r}) exceeds tol={tol!r}."
        )


def _assert_int8_grid(
    t: Tensor,
    scale: Tensor,
    qmin: int,
    qmax: int,
    tol: float | None,
    tag: str,
    kind: str,
) -> None:
    """Assert that ``t / scale`` is an integer inside ``[qmin, qmax]``.

    Args:
        t: Dequantized tensor (``W_hat`` or ``X_hat``).
        scale: The per-row scale that produced ``t``.
        qmin: Lower bound of the integer grid.
        qmax: Upper bound of the integer grid.
        tol: Maximum allowed deviation from the integer grid; ``None`` derives it from the dtype.
        tag: Invariant name used in the error messages.
        kind: Name of the quantized tensor, used in the error messages.

    Raises:
        AssertionError: If an element is not integral within ``tol`` or falls outside the grid.
    """
    ratio = _ratio(t, scale, tag)
    bound = _grid_tolerance(ratio, qmin, qmax) if tol is None else tol
    rounded = torch.round(ratio)
    deviation = (ratio - rounded).abs()
    index, value = _worst(deviation)
    if value > bound:
        raise AssertionError(
            f"{tag} violated: max |{kind}/s - round({kind}/s)| = {value!r} at index {index} "
            f"({kind}={float(t[index])!r}, {kind}/s={float(ratio[index])!r}) exceeds "
            f"tol={bound!r}; the dequantized value is not on the integer grid of its own scale."
        )
    outside = (rounded < qmin) | (rounded > qmax)
    if bool(outside.any()):
        magnitude = torch.where(outside, rounded.abs(), torch.zeros_like(rounded))
        index, _ = _worst(magnitude)
        raise AssertionError(
            f"{tag} violated: {int(outside.sum())} element(s) fall outside [{qmin}, {qmax}]; worst "
            f"is round({kind}/s)={float(rounded[index])!r} at index {index}."
        )


def assert_int8_weight_invariant(
    w_hat: Tensor,
    scale: Tensor,
    qmin: int = -127,
    qmax: int = 127,
    tol: float | None = None,
) -> None:
    """Assert invariant A2: ``W_hat / s_j`` is an integer in ``[qmin, qmax]``.

    The dequantize/requantize round trip is not exact in floating point -- ``W_hat`` holds
    ``fl(s * q)``, so dividing by ``s`` returns ``q`` only up to the rounding of that multiply and
    of the division -- which is why the tolerance defaults to ``None`` and is then derived from the
    dtype as ``2 * eps * max(|qmin|, |qmax|)``. That bound accepts every correctly quantized tensor
    and still rejects a scale-drift bug, whose deviation is orders of magnitude larger. A caller
    checking a tensor stored in a reduced-precision format MUST pass an explicit, documented
    tolerance.

    Args:
        w_hat: Dequantized INT8 weight ``s_j * q[j, i]``, shape ``[out, in]``.
        scale: The ``[out, 1]`` per-output-channel scale that produced ``w_hat``.
        qmin: Lower bound of the weight grid (default ``-127``, symmetric).
        qmax: Upper bound of the weight grid (default ``127``).
        tol: Maximum allowed deviation from the integer grid; ``None`` derives it from the dtype.

    Raises:
        AssertionError: If an element is not integral within ``tol`` or leaves the grid.
    """
    _assert_int8_grid(w_hat, scale, qmin, qmax, tol, "A2", "W_hat")


def assert_int8_act_invariant(
    x_hat: Tensor,
    scale: Tensor,
    qmin: int = -128,
    qmax: int = 127,
    tol: float | None = None,
) -> None:
    """Assert invariant A3: ``X_hat / s_n`` is an integer in ``[qmin, qmax]``.

    The activation grid is ``[-128, 127]`` while the weight grid is ``[-127, 127]``; that asymmetry
    is specified in ``docs/04`` §8.2/§8.3 and MUST NOT be "fixed".

    As for A2, the round trip is only exact up to floating-point rounding, so ``tol=None`` derives
    the bound ``2 * eps * max(|qmin|, |qmax|)`` from the dtype. An activation that was dequantized
    into FP16/BF16 cannot satisfy an FP32-tight bound, because ``s_n * q`` is not representable in
    those formats, and MUST be checked with an explicit tolerance the caller documents.

    Args:
        x_hat: Dequantized INT8 activation ``s_n * q[n, f]``.
        scale: The per-token scale that produced ``x_hat``, broadcastable against ``x_hat``.
        qmin: Lower bound of the activation grid (default ``-128``).
        qmax: Upper bound of the activation grid (default ``127``).
        tol: Maximum allowed deviation from the integer grid; ``None`` derives it from the dtype.

    Raises:
        AssertionError: If an element is not integral within ``tol`` or leaves the grid.
    """
    _assert_int8_grid(x_hat, scale, qmin, qmax, tol, "A3", "X_hat")


def assert_scales_finite_positive(scale: Tensor) -> None:
    """Assert invariant A4: every scale is finite and strictly positive.

    A zero scale would divide by zero in the quantizer, and a non-finite one would poison the whole
    forward pass. Every scale in this package is floored with ``clamp(min=eps)`` to make that
    impossible by construction (``docs/04`` §8.5).

    Args:
        scale: Scale tensor of any shape.

    Raises:
        AssertionError: If any entry is not finite or is not ``> 0``; the message names the first
            offending indices.
    """
    finite = torch.isfinite(scale)
    if not bool(finite.all()):
        offenders = torch.nonzero(~finite).reshape(-1)[:8].tolist()
        raise AssertionError(
            f"A4 violated: {int((~finite).sum())} scale(s) are not finite, e.g. at flat index "
            f"{offenders}."
        )
    positive = scale > 0
    if not bool(positive.all()):
        offenders = torch.nonzero(~positive).reshape(-1)[:8].tolist()
        raise AssertionError(
            f"A4 violated: {int((~positive).sum())} scale(s) are not > 0, e.g. at flat index "
            f"{offenders}."
        )


def assert_int8_full_range(
    w_hat: Tensor,
    scale: Tensor,
    qmax: int = 127,
    tol: float = 0.0,
    qmin: int | None = None,
) -> None:
    """Assert invariant A5: every output channel uses the full range of its grid.

    ``max |W_hat[j, :]| == qmax_eff * s_j`` must hold for every row ``j``, where
    ``qmax_eff = max(|qmin|, |qmax|)``. That matters under convention B (docs/04 §14.3): an int2 grid
    is ``(-2, +1)``, so the extreme magnitude a correctly quantized channel can reach is ``2 * s_j``,
    not ``1 * s_j``. Passing only ``qmax=1`` and asserting ``max|W_hat| == 1 * s_j`` would fail on
    every tensor the int2 branch produces correctly -- a bug in the invariant, not in the quantizer,
    and the reason ``qmin`` is accepted here. Omitting ``qmin`` keeps the historical ``qmax``-only
    reading, so the int8 default is unchanged.

    A channel whose latent weights are identically zero has a scale pinned at the epsilon floor and
    cannot satisfy this: such a channel is a genuine violation and MUST be reported rather than
    silently skipped, which is why a deliberately zeroed row (for example the ``padding_idx`` row of
    :class:`~momqge.quantization.layers.QuantEmbedding`) MUST be sliced out before the call.

    Args:
        w_hat: Dequantized weight, shape ``[out, in]``.
        scale: The ``[out, 1]`` per-output-channel scale (a scalar is broadcast).
        qmax: Upper bound of the grid (default ``127``).
        tol: Maximum allowed absolute deviation from ``qmax_eff * s_j``.
        qmin: Lower bound of the grid. When given, the asserted extreme is
            ``max(abs(qmin), abs(qmax))`` instead of ``qmax`` alone.

    Raises:
        ValueError: If ``w_hat`` is not at least 2-D or ``scale`` does not broadcast per row.
        AssertionError: If any channel misses the full range; the message names the worst channel.
    """
    if w_hat.ndim < 2:
        raise ValueError(
            f"assert_int8_full_range expects a [out, in] tensor, got shape {tuple(w_hat.shape)}"
        )
    flat_scale = scale.reshape(-1)
    if flat_scale.numel() not in (1, w_hat.shape[0]):
        raise ValueError(
            f"scale must hold one value per output channel ({w_hat.shape[0]}) or a single scalar, "
            f"got {flat_scale.numel()}"
        )
    qmax_eff = max(abs(qmin), abs(qmax)) if qmin is not None else abs(qmax)
    per_channel = w_hat.abs().amax(dim=1)
    target = flat_scale * float(qmax_eff)
    deviation = (per_channel - target).abs()
    index, value = _worst(deviation)
    if value > tol:
        channel = index[0] if index else 0
        raise AssertionError(
            f"A5 violated: channel {channel} reaches max|W_hat|={float(per_channel[channel])!r} "
            f"but qmax*s_j={float(target[channel])!r} (deviation {value!r} > tol={tol!r}). A "
            "channel that does not use the full range has a collapsed scale or is entirely zero."
        )


def ternary_symbol_histogram(w_hat: Tensor, scale: Tensor) -> dict[str, float]:
    """Return the fraction of ternary symbols in each of the three classes.

    The fractions are computed on ``round(W_hat / alpha)``, so they are robust to the last-bit noise
    a dequantize/requantize round trip may introduce. For a zero-mean Gaussian init the expected
    split is about 0.345 / 0.310 / 0.345 (neg / zero / pos), i.e. about 69% non-zero (``docs/04``
    §8.1).

    Args:
        w_hat: Dequantized ternary weight ``alpha * q``.
        scale: The 0-dim abs-mean scale ``alpha``.

    Returns:
        A dict with keys ``"neg"``, ``"zero"`` and ``"pos"`` whose values are Python floats summing
        to 1.0 (up to floating-point rounding).

    Raises:
        AssertionError: If the scale or the ratio is not finite.
        ValueError: If ``w_hat`` is empty.
    """
    symbols = torch.round(_ratio(w_hat, scale, "ternary_symbol_histogram"))
    total = symbols.numel()
    if total == 0:
        raise ValueError("ternary_symbol_histogram requires a non-empty tensor")
    return {
        "neg": float((symbols == -1).sum().item()) / total,
        "zero": float((symbols == 0).sum().item()) / total,
        "pos": float((symbols == 1).sum().item()) / total,
    }


def quantization_error(w: Tensor, w_hat: Tensor) -> Tensor:
    """Return the relative quantization error ``||W_hat - W|| / ||W||``.

    This is the direct measure of what quantization costs, and the quantity logged per tensor
    (``docs/03`` §11.1). ``docs/04`` §11 gives the reference magnitudes for a Gaussian weight
    tensor: roughly 0.8% of the weight standard deviation for INT8 per-output-channel and roughly
    54% for ternary abs-mean, a ratio of order 68x.

    Args:
        w: Latent weight tensor.
        w_hat: Dequantized weight tensor of the same shape.

    Returns:
        A detached 0-dim tensor holding the relative error. It is ``inf`` when ``||W||`` is zero.
    """
    work_w = _work(w)
    work_hat = _work(w_hat)
    with torch.no_grad():
        return torch.linalg.vector_norm(work_hat - work_w) / torch.linalg.vector_norm(work_w)


def check_all_invariants(
    w_hat: Tensor,
    scale: Tensor,
    precision: str,
    qmin: int | None = None,
    qmax: int | None = None,
    tol: float | None = None,
    full_range: bool = False,
) -> None:
    """Run A4 and the precision-specific invariant in one call.

    Convenience wrapper for the training loop: A4 (finite, positive scales) always runs first, then
    A1 for ``"ternary"`` and A2 for each of the uniform levels ``"int2"``, ``"int4"``, ``"int8"`` --
    all three share the already-generic grid check, differing only in their default ``qmin``/``qmax``
    -- and A3 for ``"int8_act"``. ``full_range=True`` adds A5 for the uniform weight cases.

    Args:
        w_hat: Dequantized tensor to check.
        scale: The scale that produced ``w_hat``.
        precision: One of ``"ternary"``, ``"int2"``, ``"int4"``, ``"int8"`` or ``"int8_act"``.
            The three uniform levels default to the convention-B grids of docs/04 §14.3.
        qmin: Lower grid bound; ``None`` selects the spec default for ``precision``.
        qmax: Upper grid bound; ``None`` selects the spec default for ``precision``.
        tol: Maximum allowed deviation from the integer grid; ``None`` keeps each invariant's own
            default (exactly ``0.0`` for A1, dtype-derived for A2/A3).
        full_range: Whether to additionally assert A5 (INT8 weights only).

    Raises:
        ValueError: If ``precision`` is unknown, or ``full_range`` is requested for a precision that
            has no A5.
        AssertionError: If any asserted invariant is violated.
    """
    assert_scales_finite_positive(scale)
    if precision == "ternary":
        assert_ternary_invariant(w_hat, scale, tol=0.0 if tol is None else tol)
        if full_range:
            raise ValueError("A5 (full range) is an INT8 invariant; it does not apply to ternary")
        return
    # Defaults come from the single grid table in `ste.UNIFORM_GRIDS` rather than a second literal
    # here: convention B's grids ARE the spec, and re-typing them would let the assertion drift from
    # the operator it exists to certify.
    if precision in UNIFORM_GRIDS:
        default_min, default_max = UNIFORM_GRIDS[precision]
        low = default_min if qmin is None else qmin
        high = default_max if qmax is None else qmax
        assert_int8_weight_invariant(w_hat, scale, qmin=low, qmax=high, tol=tol)
        if full_range:
            if abs(low) != abs(high):
                # A5 is a property of a SYMMETRIC grid. The scale is `row_max / max(|qmin|, |qmax|)`,
                # so the channel that attains the row maximum maps to exactly +/-max(|qmin|,|qmax|) --
                # and on an asymmetric grid such as convention B's int2 `(-2, +1)` a POSITIVE row
                # maximum is then clipped back to `+1`, leaving that channel a factor of two short of
                # `qmax_eff * s_j` even though it quantized correctly. Treating that as a violation
                # would flag roughly half of every correctly quantized int2 tensor.
                raise ValueError(
                    f"A5 (full range) presumes a symmetric grid; {precision!r} uses [{low}, {high}]. "
                    "Use assert_int8_full_range directly with a known-symmetric grid, or "
                    "assert_int2_uses_negative_tail for the int2 liveness check (docs/04 §14.3)."
                )
            assert_int8_full_range(w_hat, scale, qmax=high, qmin=low)
        return
    if precision == "int8_act":
        low = -128 if qmin is None else qmin
        high = 127 if qmax is None else qmax
        if full_range:
            raise ValueError(
                "A5 (full range) is a weight invariant; it does not apply to activations"
            )
        assert_int8_act_invariant(w_hat, scale, qmin=low, qmax=high, tol=tol)
        return
    raise ValueError(
        f"unknown precision {precision!r}; expected 'ternary', 'int2', 'int4', 'int8' or 'int8_act'"
    )


def assert_int2_uses_negative_tail(w_hat: Tensor, scale: Tensor, tol: float = 1e-6) -> None:
    """Assert invariant B3: the int2 branch really reaches its ``-2`` symbol.

    docs/04 §14.3 records the specific drafting bug this guards: a ``b``-bit grid computed as the
    symmetric ``2^(b-1) - 1`` range gives int2 the set ``{-1, 0, +1}``, which is the ternary operator
    wearing a different name -- three symbols in a two-bit container, and every metric still looks
    plausible. A correctly quantized int2 tensor on a non-degenerate weight MUST contain at least one
    element equal to ``qmin * s_j``.

    This is deliberately a *separate* assertion from A2 rather than an extension of it: A2 checks that
    every value lies on the grid, which ``{-1, 0, +1}`` satisfies. Only a liveness check on the
    negative tail distinguishes the two.

    Args:
        w_hat: Dequantized int2 weight, shape ``[out, in]``.
        scale: The ``[out, 1]`` per-output-channel scale that produced ``w_hat``.
        tol: Absolute slack, in grid units, on the comparison against ``-2``.

    Raises:
        ValueError: If ``w_hat`` is not at least 2-D.
        AssertionError: If no element of a non-degenerate tensor uses the ``-2`` symbol.
    """
    if w_hat.ndim < 2:
        raise ValueError(
            f"assert_int2_uses_negative_tail expects a [out, in] tensor, got shape {tuple(w_hat.shape)}"
        )
    ratio = _ratio(w_hat, scale, "B3")
    rounded = torch.round(ratio)
    if bool((ratio + 2.0).abs().le(tol).any()):
        return
    if bool((rounded == 0).all()):
        # An all-zero tensor is degenerate rather than wrong: nothing reached any symbol at all.
        return
    symbols = sorted({int(v) for v in rounded.unique().tolist()})
    raise AssertionError(
        f"B3 violated: the int2 branch never emitted its -2 symbol; the observed symbol set is "
        f"{symbols}. A three-symbol set {{-1, 0, 1}} means the int2 grid silently degraded into the "
        "ternary operator -- the divisor is almost certainly 2**(b-1)-1 rather than "
        "max(|qmin|, |qmax|) (docs/04 §14.3)."
    )
