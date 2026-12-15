"""The learnable precision controller: one ``[E, 4]`` parameter and nothing else.

Each expert ``e`` owns a logits vector ``alpha_e`` over the four levels
``("ternary", "int2", "int4", "int8")``, and its precision distribution is

    P(b | e) = softmax(alpha_e / tau)                                   (Stages 1-3, soft)
    P(b | e) = onehot(argmax_b alpha_e_b)                               (Stage 4, hard)

The expert weight is then the mixture ``W_eff = sum_b P(b|e) * Q_b(W)`` built by
:func:`momqge.quantization.ste.precision_mixture`, and the budget term penalizes the pool's total
cost against a target (docs/03 §14.5).

Two properties are the reason this file exists separately, and both are enforced *by the type
signature* rather than by discipline:

**Invariant B6 -- the controller is exactly one learnable tensor.** ``alpha`` is its only
``nn.Parameter``: no bias, no sub-network, no learned temperature. At the reference geometry that
is ``10 * 4 = 40`` parameters for the whole model (docs/01 §13.4), which is what makes the
precision decision auditable -- a trained ``alpha`` can be printed and read.

**Decoupling rule 1 -- the controller never sees the router.** The constructor takes
``num_experts`` and configuration only; no forward method accepts a router tensor, and with the
pool-level reading of the budget no per-expert traffic statistic is ever needed. ``L_budget`` is
therefore a pure function of ``P``, so it is *impossible* for the controller to chase tokens, and
impossible for the router to chase bits.

Because the controller is a property of the expert *inventory* rather than of a layer, exactly one
instance is owned by the model (docs/01 §13.4 decision D1) and its ``P`` is passed down to every
block. Summing ``L_budget`` per layer would multiply it by depth.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from momqge.quantization.ste import PRECISION_CHOICES, PRECISION_COSTS_PHYSICAL

__all__ = ["PrecisionController"]


class PrecisionController(nn.Module):
    """Per-expert logits over the four quantization levels, plus the budget loss they induce.

    Shapes: ``alpha`` ``[E, 4]`` -> probabilities ``[E, 4]`` -> one scalar budget loss.
    """

    def __init__(
        self,
        num_experts: int,
        *,
        temperature: float = 2.0,
        budget_target: float = 32.0,
        costs: tuple[float, ...] = PRECISION_COSTS_PHYSICAL,
    ) -> None:
        """Create the controller.

        Args:
            num_experts: ``E``, the size of the expert inventory it describes.
            temperature: Softmax temperature ``tau``. Higher means a flatter, more exploratory
                mixture in Stages 1-3.
            budget_target: ``B_target``, the pool cost the budget loss pulls toward. With physical
                costs and ``u_e = 1`` this is in bits-per-weight summed over experts.
            costs: The per-level cost vector, in :data:`PRECISION_CHOICES` order. Pass
                ``PRECISION_COSTS_THEORETICAL`` for the information-theoretic accounting; the two
                MUST NOT be mixed inside one number (docs/04 §14.7).

        Raises:
            ValueError: If ``num_experts`` or ``temperature`` is not positive, or ``costs`` does not
                have one entry per precision.
        """
        super().__init__()
        if num_experts <= 0:
            raise ValueError(f"num_experts MUST be positive, got {num_experts}")
        if temperature <= 0:
            raise ValueError(f"temperature MUST be positive, got {temperature}")
        if len(costs) != len(PRECISION_CHOICES):
            raise ValueError(
                f"costs MUST hold one entry per precision {PRECISION_CHOICES}, got {len(costs)}"
            )
        if any(float(cost) <= 0 for cost in costs):
            raise ValueError(f"every cost MUST be positive, got {costs}")
        self.num_experts = int(num_experts)
        self.costs = tuple(float(cost) for cost in costs)
        self.budget_target = float(budget_target)
        # Plain attributes, deliberately NOT buffers: they are run policy, not state to checkpoint
        # as tensors, and the trainer anneals/flips them without a config state machine.
        self.tau = float(temperature)
        self.hard = False
        # Zero init => a uniform P at step 0, so the budget starts at a known anchor
        # (10 experts x 4.0 physical = 40.0, L_budget = (40 - 32)^2 = 64.0).
        self.alpha = nn.Parameter(torch.zeros(self.num_experts, len(PRECISION_CHOICES)))

    def probabilities(self) -> Tensor:
        """Return the ``[E, 4]`` precision distribution actually consumed by the experts.

        Returns:
            FP32 rows summing to 1. In soft mode each row is ``softmax(alpha_e / tau)``; in hard
            mode each row is the one-hot selection, whose gradient is zero -- which is exactly the
            Stage-4 semantics, and why hardening freezes the unselected entries of ``alpha``
            (docs/05 §13.10).
        """
        if self.hard:
            return F.one_hot(self.selected_index(), len(PRECISION_CHOICES)).float()
        return F.softmax(self.alpha.float() / self.tau, dim=-1)

    def selected_index(self) -> Tensor:
        """Return each expert's argmax branch, breaking ties by lowest index.

        ``alpha.max(dim=-1).indices`` is used rather than ``torch.argmax`` because the latter's
        tie-breaking is implementation-defined, and docs/04 §14.6 requires the tie-break rule to be
        recorded and reproducible. At zero init every row is a four-way tie, so this is not a
        hypothetical: ``selected_index()`` MUST return ``[0, 0, ...]`` on a fresh controller.

        Returns:
            An ``[E]`` int64 tensor of indices into :data:`PRECISION_CHOICES`.
        """
        return self.alpha.detach().max(dim=-1).indices

    def selected_names(self) -> List[str]:
        """Return the selected level name per expert, for the checkpoint and the manifest.

        Returns:
            A list of ``E`` strings drawn from :data:`PRECISION_CHOICES`.
        """
        return [PRECISION_CHOICES[int(index)] for index in self.selected_index()]

    def budget_value(self) -> Tensor:
        """Return the pool's total cost ``sum_e (P_e . costs)`` with ``u_e = 1``.

        Reading 2 of docs/03 §14.5: the budget is a property of the expert *pool*, not of the
        traffic each expert happens to receive. Reading 1 weights ``B_e`` by the dispatch fraction
        ``u_e = f_e``, which couples the controller to the router and -- as docs/03 §14.5 notes --
        "is a route to expert collapse driven by the budget loss": making an expert cheap also
        makes it un-attractive, which lowers ``f_e``, which further lowers its contribution.

        Returns:
            A 0-dim tensor, differentiable into ``alpha``.
        """
        costs = torch.tensor(self.costs, dtype=self.alpha.dtype, device=self.alpha.device)
        return (self.probabilities() * costs).sum()

    def budget_loss(self) -> Tensor:
        """Return the UNWEIGHTED budget penalty ``(budget_value - B_target) ** 2``.

        Returns:
            A 0-dim tensor. Zero when the pool already costs exactly ``B_target``.
        """
        return (self.budget_value() - self.budget_target) ** 2

    def metric_tensors(self) -> Dict[str, Tensor]:
        """Return the controller telemetry as detached 0-dim tensors, on-device.

        Split out from :meth:`metrics` so the caller can decide WHEN to pay for the host
        synchronization: every ``.item()`` stalls the CPU against the device queue, and this dict is
        rebuilt on every forward.

        Returns:
            ``budget_value`` and ``budget_target``, ``precision_entropy`` (mean softmax entropy,
            which falls as the decision hardens), ``alpha_drift`` (mean ``|alpha|``, distance from
            the all-zero init -- no buffer needed to track the start), the configured ``tau`` and
            ``hard``, and a ``precision_<level>`` occupancy fraction per level.
        """
        with torch.no_grad():
            probs = self.probabilities()
            entropy = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1).mean()
            reference = probs.sum(dim=-1)[0]  # 0-dim tensor carrying device and dtype
            metrics: Dict[str, Tensor] = {
                "budget_value": self.budget_value().float(),
                "budget_target": reference.new_tensor(self.budget_target),
                "precision_entropy": entropy.float(),
                "alpha_drift": self.alpha.detach().abs().mean().float(),
                "controller_temperature": reference.new_tensor(self.tau),
                "controller_hard": reference.new_tensor(1.0 if self.hard else 0.0),
            }
            for index, name in enumerate(PRECISION_CHOICES):
                metrics[f"precision_{name}"] = probs[:, index].mean().float()
            return metrics

    def metrics(self) -> Dict[str, float]:
        """Summarize the controller's state for training telemetry.

        Returns:
            :meth:`metric_tensors` materialized as Python floats. The whole bundle crosses to the
            host in a SINGLE transfer rather than one ``.item()`` per key.
        """
        tensors = self.metric_tensors()
        names = list(tensors)
        values = torch.stack([tensors[k].reshape(()) for k in names]).tolist()
        return dict(zip(names, values))
