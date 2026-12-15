"""The combined training loss for MoMQGE (docs/03 §5, docs/05 §6.2).

The objective is the language-modeling cross-entropy plus a weighted load-balancing term:

``L = CE(logits, targets) + lambda_balance * sum_layers L_balance``

where ``lambda_balance`` is ``moe.aux_loss_coefficient`` (0.01) and ``L_balance`` is the
per-layer auxiliary loss the model already summed across blocks. Keeping the weight here,
rather than baked into the model, matches docs/05 §6.2: the router reports the RAW
``L_balance`` so the coefficient can be swept per variant without rebuilding the model.

Pad positions are ignored via ``ignore_index`` so a variable-length batch padded with
``<pad>`` contributes no loss (docs/02 §14). At step 0 with a ones/normal-initialized head the
CE is expected to be near ``log(V)`` (8.987 for ``V=8000``), the sanity anchor of docs/03 §9.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch.nn.functional as F
from torch import Tensor

__all__ = ["LossOutput", "combined_loss"]


class LossOutput(NamedTuple):
    """The decomposed training loss.

    Attributes:
        total: The scalar actually differentiated, ``ce + lambda_balance * aux_loss``.
        ce: The unweighted cross-entropy scalar, for logging perplexity.
        aux_loss: The (weighted) load-balancing contribution actually added, for logging.
    """

    total: Tensor
    ce: Tensor
    aux_loss: Tensor


def combined_loss(
    logits: Tensor,
    targets: Tensor,
    aux_loss: Tensor,
    lambda_balance: float,
    ignore_index: Optional[int] = None,
) -> LossOutput:
    """Compute the cross-entropy plus the weighted load-balancing loss.

    Args:
        logits: Model output ``[B, T, V]``.
        targets: Next-token ids ``[B, T]`` (already shifted from ``logits`` by the caller).
        aux_loss: The model's summed RAW load-balancing loss (a scalar tensor).
        lambda_balance: ``moe.aux_loss_coefficient``.
        ignore_index: The ``<pad>`` id to exclude from the CE, or ``None``.

    Returns:
        A :class:`LossOutput`. ``total`` carries gradients to both the LM weights and the
        router (through ``aux_loss``).
    """
    b, t, v = logits.shape
    flat_logits = logits.reshape(b * t, v)
    flat_targets = targets.reshape(b * t)
    ce = F.cross_entropy(flat_logits, flat_targets, ignore_index=_sentinel(ignore_index))
    weighted_aux = float(lambda_balance) * aux_loss
    total = ce + weighted_aux
    return LossOutput(total=total, ce=ce, aux_loss=weighted_aux)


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
