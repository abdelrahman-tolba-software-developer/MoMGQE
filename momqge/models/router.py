"""Global learned router for the MoMQGE MoE sublayer (docs/05 §6).

One router per layer selects ``top_k`` experts over the WHOLE expert pool — never per
group — so an INT8 expert and a ternary expert compete for the same slot (docs/05 §5).
The expert indices ``0 .. precise_experts-1`` are the INT8 pool and the remaining indices
are the ternary pool; the router is blind to that split except through the ``share_precise``
telemetry signal.

Precision contract (docs/01 §9, docs/05 §6):

* the router weight is an FP32 latent master weight, and the router *runs* in FP16
  (``moe.router_precision``);
* the router input is cast to ``moe.router_input_dtype`` (FP32 in the reference config) so
  the gating dot-product is not starved of precision before the softmax;
* the aggregate output precision is FP16 (``moe.aggregation_precision``), enforced by the
  dispatcher in :mod:`momqge.models.moe`.

Two signals are returned for every call: the raw load-balancing auxiliary loss
(docs/05 §6.2) and the routing telemetry (``share_precise`` and per-expert fractions) that
docs/05 §9 requires the training loop to log.

No capacity factor and no token dropping are applied: the reference baseline dispatches
every token to its selected experts (``moe.capacity_factor`` is ``None``).
"""

from __future__ import annotations

from typing import Dict, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["RouterOutput", "TopKRouter"]


class RouterOutput(NamedTuple):
    """The decisions and telemetry produced by one router call.

    Attributes:
        topk_weights: Normalized gate weights ``[N, top_k]`` for the selected experts,
            summing to 1 along the expert axis per token.
        topk_indices: Selected expert ids ``[N, top_k]``.
        router_probs: Full softmax probabilities ``[N, E]`` over all experts, used for the
            auxiliary loss.
        aux_loss: Scalar load-balancing loss ``E * sum_e f_e * P_e`` (docs/05 §6.2),
            UNWEIGHTED — the training loop multiplies it by ``moe.aux_loss_coefficient``.
        metrics: Routing telemetry keyed by name, all Python floats.
    """

    topk_weights: Tensor
    topk_indices: Tensor
    router_probs: Tensor
    aux_loss: Tensor
    metrics: Dict[str, float]


class TopKRouter(nn.Module):
    """Learned single-layer top-k router over a mixed-precision expert pool.

    Shapes: input tokens ``[N, d_model]`` -> ``topk_weights``/``topk_indices`` ``[N, top_k]``.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int,
        *,
        precise_experts: int = 0,
        input_dtype: str = "fp32",
    ) -> None:
        """Create the router projection.

        Args:
            d_model: Residual-stream width ``d``.
            num_experts: Total routed experts ``E`` (INT8 pool + ternary pool).
            top_k: Experts selected per token; ``top_k <= num_experts``.
            precise_experts: Count of leading INT8 expert indices, used only for the
                ``share_precise`` metric.
            input_dtype: Cast the input to this precision before the gate, normally
                ``"fp32"`` (``moe.router_input_dtype``).

        Raises:
            ValueError: If the geometry is inconsistent (``top_k`` out of ``[1, E]``).
        """
        super().__init__()
        if num_experts <= 0:
            raise ValueError(f"num_experts MUST be positive, got {num_experts}")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k MUST be in [1, num_experts], got top_k={top_k}, E={num_experts}")
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.precise_experts = int(precise_experts)
        self.input_dtype = input_dtype
        self.gate = nn.Linear(self.d_model, self.num_experts, bias=False)

    def forward(self, x: Tensor) -> RouterOutput:
        """Route ``N`` tokens to ``top_k`` experts and compute the load-balancing signal.

        Args:
            x: Flattened token activations ``[N, d_model]``.

        Returns:
            A :class:`RouterOutput`. ``aux_loss`` is differentiable through ``router_probs``
            so it contributes a gradient to the router weights.
        """
        gate_in = x.to(_dtype_from_name(self.input_dtype, x.device))
        logits = self.gate(gate_in)  # runs under autocast in FP16 (docs/01 §9)
        router_probs = F.softmax(logits.float(), dim=-1)  # softmax in FP32 for stability

        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # Renormalize the selected gates so they sum to 1 per token (docs/05 §6.1); the
        # denominator is clamped to stay finite for a degenerate all-zero selection.
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        aux_loss, metrics = self._load_balance(router_probs, topk_indices)
        return RouterOutput(
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            router_probs=router_probs,
            aux_loss=aux_loss,
            metrics=metrics,
        )

    def _load_balance(
        self, router_probs: Tensor, topk_indices: Tensor
    ) -> tuple[Tensor, Dict[str, float]]:
        """Compute the auxiliary loss and routing telemetry (docs/05 §6.2, §9).

        ``L_balance = E * sum_e f_e * P_e`` where ``f_e`` is the fraction of tokens for which
        expert ``e`` was selected in the top-k and ``P_e`` is the mean router probability
        assigned to ``e``. Minimizing it drives the load ``f`` toward uniform while the
        ``P`` factor keeps the term differentiable for the router.

        Args:
            router_probs: Full softmax probabilities ``[N, E]``.
            topk_indices: Selected expert ids ``[N, top_k]``.

        Returns:
            ``(aux_loss, metrics)``. ``metrics`` contains ``share_precise`` (the fraction of
            token-expert assignments that landed on the INT8 pool), ``max_violation`` (how far
            the busiest expert exceeds the uniform-load reference), and ``aux_loss``.
        """
        n_tokens = router_probs.size(0)
        # f_e: per-expert dispatch fraction over all token slots, sums to 1 (docs/05 §6.2).
        counts = F.one_hot(topk_indices, num_classes=self.num_experts).sum(dim=(0, 1)).float()
        dispatch_fraction = counts / max(float(n_tokens * self.top_k), 1.0)
        # P_e: mean soft probability, differentiable.
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(dispatch_fraction * mean_prob)

        with torch.no_grad():
            # f_e already sums to 1 over experts, so the null expectation of the precise-pool
            # share is precise_experts / num_experts (0.2 for 2-of-10), docs/05 §9.
            share_precise = float(dispatch_fraction[: self.precise_experts].sum().item())
            uniform = 1.0 / self.num_experts
            max_violation = float((dispatch_fraction.max() - uniform).item())
            metrics = {
                "share_precise": share_precise,
                "max_violation": max_violation,
                "aux_loss": float(aux_loss.item()),
            }
        return aux_loss, metrics


def _dtype_from_name(name: str, device: torch.device) -> torch.dtype:
    """Map a precision name to a ``torch.dtype``.

    Args:
        name: One of ``"fp32"``, ``"fp16"``, ``"bf16"``.
        device: Unused except to keep the call site device-explicit.

    Returns:
        The corresponding ``torch.dtype``.

    Raises:
        ValueError: If ``name`` is not a recognized precision.
    """
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported precision name {name!r} (device {device})")
