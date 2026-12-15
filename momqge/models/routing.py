"""Downstream expert selection: everything v1 kept inside the router, now outside it.

The requirement is structural, not conventional: "apply softmax + global Top-K selection
downstream, outside the router module". Putting these functions in :mod:`momqge.models.router`
would satisfy it in spirit but not in fact, because a Python module *is* the file -- a reviewer
could not tell by looking at ``router.py`` whether the router had been given a decision it was
supposed to delegate. Living in a separate file means ``MLPRouter`` cannot reach a top-k without
importing it, and the decoupling is visible in the dependency graph.

Nothing here mentions precision, bits, or expert pools. That absence IS decoupling rule 1: the
selection path has no vocabulary for "which expert is expensive", so it cannot reward one.

Term definitions (docs/05 §13.2, §13.3, §13.6):

* ``L_balance = E * sum_e f_e * P_e`` -- Switch-Transformers load balancing, mathematically
  unchanged from v1 and expert-symmetric by construction.
* ``L_z = mean( logsumexp(logits, -1) ** 2 )`` -- the z-loss, computed on **pre-softmax** logits.
* renormalized top-k gates, with the denominator floored at ``1e-8`` (docs/05 §13.3), tightened
  from v1's ``1e-9``.
"""

from __future__ import annotations

from typing import Dict, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["Routing", "load_balance_loss", "route", "routing_metrics", "z_loss"]


class Routing(NamedTuple):
    """The four values a MoE layer needs after one selection.

    Attributes:
        logits: The router's raw ``[N, E]`` scores. Carried explicitly because ``L_z`` needs
            pre-softmax values; caching them on the router module instead would be non-reentrant
            and silently stale under gradient accumulation.
        router_probs: The FP32 softmax over all experts, ``[N, E]``.
        topk_indices: Selected expert ids ``[N, k]``.
        topk_weights: Renormalized gate weights ``[N, k]``, summing to 1 per token.
    """

    logits: Tensor
    router_probs: Tensor
    topk_indices: Tensor
    topk_weights: Tensor


def route(logits: Tensor, top_k: int) -> Routing:
    """Apply softmax, the global top-k and the gate renormalization to raw logits.

    Args:
        logits: Raw router scores ``[N, E]``, any float dtype.
        top_k: Experts to select per token; ``1 <= top_k <= E``.

    Returns:
        A :class:`Routing`. The softmax runs in FP32 regardless of the input dtype; the top-k is
        global across the whole expert pool, never per group.

    Raises:
        ValueError: If ``top_k`` is outside ``[1, E]``.
    """
    num_experts = logits.size(-1)
    if not 1 <= top_k <= num_experts:
        raise ValueError(f"top_k MUST be in [1, num_experts], got top_k={top_k}, E={num_experts}")
    router_probs = F.softmax(logits.float(), dim=-1)
    topk_probs, topk_indices = torch.topk(router_probs, top_k, dim=-1)
    # Renormalize the selected gates so they sum to 1 per token (docs/05 §6.1). The floor is 1e-8
    # rather than v1's 1e-9: docs/05 §13.3 tightens it because a degenerate top-1 selection can put
    # an arbitrarily small probability in the denominator.
    denominator = topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    topk_weights = topk_probs / denominator
    return Routing(
        logits=logits,
        router_probs=router_probs,
        topk_indices=topk_indices,
        topk_weights=topk_weights,
    )


def load_balance_loss(
    router_probs: Tensor, topk_indices: Tensor, num_experts: int, top_k: int
) -> Tensor:
    """Return the UNWEIGHTED load-balancing loss ``E * sum_e f_e * P_e`` (docs/05 §6.2).

    ``f_e`` is the fraction of token-expert assignments that reached expert ``e`` (a hard count, so
    not differentiable), and ``P_e`` is the mean router probability assigned to ``e`` (soft, so the
    term does carry a gradient into the router). Minimizing the product drives ``f`` toward uniform.

    Args:
        router_probs: Full softmax probabilities ``[N, E]``.
        topk_indices: Selected expert ids ``[N, k]``.
        num_experts: ``E``.
        top_k: Experts selected per token.

    Returns:
        A scalar tensor. Expert-symmetric: no index receives a different weight because of its
        precision, so this term cannot encourage high-precision experts to take more traffic.
    """
    n_tokens = router_probs.size(0)
    counts = F.one_hot(topk_indices, num_classes=num_experts).sum(dim=(0, 1)).float()
    dispatch_fraction = counts / max(float(n_tokens * top_k), 1.0)
    mean_prob = router_probs.mean(dim=0)
    return num_experts * torch.sum(dispatch_fraction * mean_prob)


def z_loss(logits: Tensor) -> Tensor:
    """Return the UNWEIGHTED z-loss ``mean( logsumexp(logits, -1) ** 2 )`` (docs/05 §13.6).

    Takes PRE-softmax logits. Softmax rows sum to 1, so the quantity the z-loss is built to control
    -- ``log(sum(exp(.)))`` of the normalizer -- is already known to be ``log(1) = 0`` once the
    normalizer has been divided out. Feeding probabilities therefore yields a term pinned inside
    ``[ln(E * e^(1/E)), ln(e + E - 1)]^2`` by the row-sum constraint alone: near-constant, essentially
    gradient-free, and unable to react to logit inflation. (docs/05 §13 states this as "identically
    0", which is true of ``log(sum(p))`` rather than of ``logsumexp(p)``; the conclusion is the same
    either way.)

    A useful absolute anchor for testing: at zero logits over ``E = 10`` experts,
    ``logsumexp`` is ``ln(10) = 2.3026``, so ``L_z = ln(10)**2 = 5.302`` -- not zero. The loss
    penalizes the *log-scale* of the logits, which is what keeps the router's gating from growing
    without bound and crowding out ``L_ce``.

    Args:
        logits: Raw router scores ``[N, E]``.

    Returns:
        A scalar tensor, averaged over tokens.
    """
    log_z = torch.logsumexp(logits.float(), dim=-1)
    return (log_z**2).mean()


def routing_metrics(routing: Routing, num_experts: int, top_k: int) -> Dict[str, Tensor]:
    """Summarize one selection as the telemetry docs/05 §9 requires.

    Args:
        routing: The :class:`Routing` to describe.
        num_experts: ``E``.
        top_k: Experts selected per token.

    Returns:
        ``{"max_violation", "balance"}`` -- how far the busiest expert exceeds the uniform-load
        reference, and the uniform-load reference itself. Computed under ``no_grad``.

        The values are DETACHED 0-DIM TENSORS rather than Python floats. Every ``.item()`` is a host
        synchronization that serializes the CPU against the queued device work, and a four-layer model
        produces several of these per forward; :meth:`momqge.models.transformer.MoMQGE._aggregate_metrics`
        therefore averages them on-device and transfers the whole bundle once.
    """
    with torch.no_grad():
        n_tokens = routing.topk_indices.size(0)
        counts = F.one_hot(routing.topk_indices, num_classes=num_experts).sum(dim=(0, 1)).float()
        dispatch_fraction = counts / max(float(n_tokens * top_k), 1.0)
        uniform = dispatch_fraction.new_tensor(1.0 / num_experts)
        return {
            "max_violation": dispatch_fraction.max() - uniform,
            "balance": uniform,
        }
