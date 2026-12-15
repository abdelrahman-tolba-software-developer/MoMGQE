"""The combined training loss for MoMQGE-LP (docs/03 §14.4, docs/05 §6.2, §13.4).

v2's objective has four terms, not two:

``L = CE(logits, targets) + lambda_balance * L_balance + lambda_z * L_z + lambda_budget * L_budget``

``L_balance`` is the SUM over layers of the raw load-balancing term, ``L_z`` the MEAN over layers of
the z-loss, and ``L_budget`` the model-level budget penalty taken ONCE. The model returns them
unweighted in a :class:`~momqge.models.moe.LossTerms`, and the coefficients live here rather than in
the model, so a sweep per docs/03 §7.5 can retune ``lambda`` without rebuilding anything.

docs/03 §14.4 marks ``lambda_z`` and ``lambda_budget`` as *blocking decisions* and gives no values;
the schema's defaults (``1e-3`` / ``1e-4``) are explicit placeholders chosen so neither term
dominates ``L_ce ~= ln(V) ~= 9`` at step 0. This is why every unweighted term is returned: a run
can be re-analysed after a sweep without being rerun.

Pad positions are ignored via ``ignore_index`` so a variable-length batch padded with
``<pad>`` contributes no loss (docs/02 §14). At step 0 with a ones/normal-initialized head the
CE is expected to be near ``log(V)`` (8.987 for ``V=8000``), the sanity anchor of docs/03 §9.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch.nn.functional as F
from torch import Tensor

from momqge.models.moe import LossTerms

__all__ = ["LossOutput", "combined_loss"]


class LossOutput(NamedTuple):
    """The decomposed four-term training loss.

    Attributes:
        total: The scalar actually differentiated, ``ce + l_bal*balance + l_z*z + l_budget*budget``.
        ce: The unweighted cross-entropy, for logging perplexity.
        balance: The RAW ``L_balance`` the model reported, before ``lambda_balance``.
        z: The RAW ``L_z``, before ``lambda_z``.
        budget: The RAW ``L_budget``, before ``lambda_budget``.

    Why the aux terms are RAW: docs/03 §14.4 marks ``lambda_z`` and ``lambda_budget`` as blocking
    decisions whose shipped values are placeholders, and plan §10 requires all four unweighted terms
    to be logged. Only raw magnitudes let a reader re-derive a term's contribution under a NEW
    coefficient from an existing run's logs; a logged ``lambda * term`` cannot be divided back out
    once ``lambda`` is itself the thing under study. ``total`` still carries the weighting, so
    nothing about the objective changes.
    """

    total: Tensor
    ce: Tensor
    balance: Tensor
    z: Tensor
    budget: Tensor


def combined_loss(
    logits: Tensor,
    targets: Tensor,
    losses: LossTerms,
    *,
    lambda_balance: float,
    lambda_z: float,
    lambda_budget: float,
    ignore_index: Optional[int] = None,
) -> LossOutput:
    """Compute the cross-entropy plus the three weighted auxiliary terms.

    Args:
        logits: Model output ``[B, T, V]``.
        targets: Next-token ids ``[B, T]`` (already shifted from ``logits`` by the caller).
        losses: The model's UNWEIGHTED :class:`~momqge.models.moe.LossTerms`.
        lambda_balance: ``moe.balance_coefficient``.
        lambda_z: ``moe.z_coefficient``.
        lambda_budget: ``moe.budget_coefficient``.
        ignore_index: The ``<pad>`` id to exclude from the CE, or ``None``.

    Returns:
        A :class:`LossOutput` whose ``balance``/``z``/``budget`` are the RAW terms and whose
        ``total`` is the weighted sum that gets differentiated. ``total`` carries gradients to the
        LM weights, the router (through ``balance`` and ``z``) and the precision controller (through
        ``budget``, which reaches ``alpha`` only through the softmax inside the controller).
    """
    b, t, v = logits.shape
    flat_logits = logits.reshape(b * t, v)
    flat_targets = targets.reshape(b * t)
    ce = F.cross_entropy(flat_logits, flat_targets, ignore_index=_sentinel(ignore_index))
    total = (
        ce + lambda_balance * losses.balance + lambda_z * losses.z + lambda_budget * losses.budget
    )
    # Only ``total`` carries the weighting; the three aux terms ride along RAW (see LossOutput).
    # The multiplication is inline rather than through named intermediates, so there is no tempting
    # half-way state in which a ``weighted_*`` local is what gets returned.
    return LossOutput(total=total, ce=ce, balance=losses.balance, z=losses.z, budget=losses.budget)


def _sentinel(ignore_index: Optional[int]) -> int:
    """Return a valid ``ignore_index`` for ``F.cross_entropy``.

    ``F.cross_entropy`` does not accept ``None``, so the no-mask case is encoded as ``-100``,
    the library's own default ignore id (which cannot be a real token id).

    Args:
        ignore_index: The pad id to ignore, or ``None``.

    Returns:
        ``ignore_index`` when given, otherwise ``-100``.
    """
    return -100 if ignore_index is None else int(ignore_index)
