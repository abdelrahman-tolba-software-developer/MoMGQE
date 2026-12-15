"""Quantization telemetry for the MoMQGE training loop.

The four signals required by ``docs/03`` §11.1 are implemented here: ternary zero-fraction per
tensor, INT8 scale statistics (min/mean/max), latent weight norm, and the step-0 ternary health
report. They are cheap reductions and SHOULD be logged every step so that scale collapse, dead
tensors and unbounded latent drift are visible while they are still cheap to diagnose.

**Fake quantization provides no memory reduction and no speedup** (``docs/04`` §7.1). These
quantities describe the *quality* apparatus -- how far the dequantized values are from the latent
ones -- and MUST NOT be used to claim a memory or latency benefit. No bits-per-weight figure is
produced here; a ternary symbol is ``log2(3) ~= 1.585`` bits under the information-theoretic
convention and 2 bits under the physical packed (INT2) convention, and those two MUST NOT be mixed.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch.nn import Module

from .invariants import assert_scales_finite_positive, ternary_symbol_histogram
from .layers import PrecisionLinear
from .ste import _work

__all__ = [
    "EXPECTED_GAUSSIAN_NONZERO_FRACTION",
    "EXPECTED_GAUSSIAN_ZERO_FRACTION",
    "int8_scale_stats",
    "latent_weight_norm",
    "step0_ternary_health",
    "ternary_zero_fraction",
]

#: Expected fraction of non-zero ternary symbols for a zero-mean Gaussian init: ``alpha = mean|W| =
#: sigma * sqrt(2/pi) ~= 0.798 sigma`` puts the decision boundary at ``0.399 sigma``, and
#: ``P(|W| > 0.399 sigma) ~= 0.69`` (``docs/04`` §8.1, §11.3).
EXPECTED_GAUSSIAN_NONZERO_FRACTION: float = 0.69

#: Expected fraction of zero ternary symbols for the same init (``1 - 0.69``).
EXPECTED_GAUSSIAN_ZERO_FRACTION: float = 0.31


def ternary_zero_fraction(w_hat: Tensor, scale: Tensor) -> Tensor:
    """Return the fraction of ternary symbols equal to zero.

    A zero fraction near 1.0 means the initialization scale is wrong relative to ``alpha`` (or the
    tensor is dead); a zero fraction near 0.0 means ``alpha`` is too small (``docs/04`` §8.1).

    Args:
        w_hat: Dequantized ternary weight ``alpha * q``.
        scale: The 0-dim abs-mean scale ``alpha``.

    Returns:
        A detached 0-dim float tensor in ``[0, 1]``.

    Raises:
        AssertionError: If the scale is not finite and positive.
        ValueError: If ``w_hat`` is empty.
    """
    assert_scales_finite_positive(scale)
    symbols = torch.round(w_hat / scale)
    if symbols.numel() == 0:
        raise ValueError("ternary_zero_fraction requires a non-empty tensor")
    with torch.no_grad():
        return (symbols == 0).to(torch.float32).mean()


def int8_scale_stats(scale: Tensor) -> dict[str, Tensor]:
    """Return min/mean/max statistics of an INT8 scale tensor.

    Logged per tensor so that scale drift is visible: a scale collapsing toward zero signals a dying
    tensor (``docs/03`` §9.4). Scales are derived from the latent weight on every forward pass, so
    they need no checkpoint and no optimizer state.

    Args:
        scale: Scale tensor of any shape.

    Returns:
        A dict with keys ``"min"``, ``"mean"`` and ``"max"``, each holding a detached 0-dim tensor.
    """
    detached = scale.detach()
    return {
        "min": detached.min(),
        "mean": detached.mean(),
        "max": detached.max(),
    }


def latent_weight_norm(w: Tensor) -> Tensor:
    """Return the Frobenius norm of a latent master weight.

    The STE gives the optimizer no signal to stop once a weight has drifted outside the useful
    quantization range (``docs/04`` §7.4), so the latent norm MUST be logged to detect unbounded
    growth (``docs/03`` §11.1).

    Args:
        w: Latent weight tensor of any shape.

    Returns:
        A detached 0-dim tensor holding ``||W||_F``.
    """
    with torch.no_grad():
        return torch.linalg.vector_norm(_work(w))


def step0_ternary_health(model: Module) -> dict[str, Any]:
    """Report the ternary symbol distribution of every ternary expert branch in a model.

    This is a required step-0 assertion (``docs/03`` §10.1, ``docs/04`` §14): if the latent weights
    are initialized too small relative to the ternary rounding threshold, every weight quantizes to
    zero, no gradient signal differentiates them, and the ternary experts output exactly zero. The
    ``healthy`` flag is ``True`` when the dequantized tensor is NOT all-zero.

    For a zero-mean Gaussian init a healthy tensor is expected to hold about **69% non-zero**
    symbols (``+-1``) and about **31% zero** symbols; ``EXPECTED_GAUSSIAN_NONZERO_FRACTION`` records
    that expectation and is reported alongside every entry so a drifting distribution is easy to
    spot.

    v2 has no dedicated ternary layer to filter on, so this walks
    :class:`~momqge.quantization.layers.PrecisionLinear` and reads its *ternary branch* out of
    :meth:`branch_reports` -- the same tensor the mixture consumes when the ternary slot carries all
    the probability mass. The module deliberately refuses to return an empty report: an
    ``isinstance`` filter that silently matches nothing would make this step-0 gate pass vacuously on
    a model with no experts at all, which is worse than failing.

    Args:
        model: Any module; its submodules are walked with ``named_modules()``.

    Returns:
        A dict keyed by module name. Each value holds ``histogram`` (the ``neg``/``zero``/``pos``
        fractions), ``nonzero_fraction``, ``zero_fraction``, ``scale``,
        ``expected_nonzero_fraction`` and the boolean ``healthy``.

    Raises:
        ValueError: If the model contains no :class:`PrecisionLinear`, i.e. nothing to report on.
    """
    report: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, PrecisionLinear):
            continue
        # PRECISION_CHOICES order puts ternary first; take it by name, not by index, so a future
        # reordering of the branch tuple cannot silently switch this report to another grid.
        branches = {branch_name: (w_hat, scale) for branch_name, w_hat, scale in module.branch_reports()}
        if "ternary" not in branches:
            continue
        w_hat, scale = branches["ternary"]
        histogram = ternary_symbol_histogram(w_hat, scale)
        nonzero = histogram["neg"] + histogram["pos"]
        report[name] = {
            "histogram": histogram,
            "nonzero_fraction": nonzero,
            "zero_fraction": histogram["zero"],
            "scale": float(scale),
            "expected_nonzero_fraction": EXPECTED_GAUSSIAN_NONZERO_FRACTION,
            "healthy": nonzero > 0.0,
        }
    if not report:
        raise ValueError(
            "step0_ternary_health found no PrecisionLinear modules, so it has nothing to assert. "
            "An empty report here means the filter matched nothing -- a rename or a model built "
            "without experts -- and reporting {} would let the step-0 health gate pass vacuously."
        )
    return report
