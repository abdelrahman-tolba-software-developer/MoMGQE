"""The MoMQGE-LP mixture-of-experts sublayer (docs/05 §5, §13.2).

A layer owns one :class:`~momqge.models.router.MLPRouter` and a single homogeneous inventory of
``num_experts`` experts. It does NOT own the precision controller: precision is a property of the
model (docs/01 §13.4 decision D1), so the ``[E, 4]`` probability table is threaded in from above on
every call. That keeps ``L_budget`` out of this file too -- summing a model-level loss per layer
would multiply it by depth.

Dispatch follows the reference Python loop of docs/05 §8: for each expert, collect the tokens that
selected it, run only those tokens through that expert, and scatter-add the gate-weighted result
back into the output. This is the baseline on purpose:

* NO capacity factor and NO token dropping -- every token is processed by each of its
  selected experts (``moe.capacity_factor`` is ``None``);
* every expert consumes and emits the SAME common output dtype, so precisions are interchangeable
  in the reduction (docs/05 §8.6 dispatcher contract);
* the aggregation is carried out in the FP16 accumulation precision
  (``moe.aggregation_precision``) before the result is added back into the residual stream.

**The shape of the loop below is load-bearing, not incidental.** Iterating experts in index order
and accumulating with ``index_add`` fixes the order in which contributions are summed before they
enter the residual -- and the FP16 residual stream is inside the byte-identical set (docs/04 §14.4).
An argsort-based dispatcher batches the same work about 24x faster, but it groups tokens per expert
differently and therefore reorders those floating-point additions. That change needs its own
``torch.equal`` gate; it does not ride along with an architecture upgrade.
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Tuple

import torch
from torch import Tensor, nn

from momqge.models.experts import SwiGLUExpert
from momqge.models.routing import Routing, load_balance_loss, route, routing_metrics, z_loss
from momqge.models.router import MLPRouter

__all__ = ["LayerLosses", "LossTerms", "MoELayer"]

_ACCUM_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class LossTerms(NamedTuple):
    """The aggregated UNWEIGHTED auxiliary terms of one forward pass, across all layers.

    Defined in ``models/`` and consumed by :func:`momqge.training.loss.combined_loss`, because the
    dependency direction is ``training -> models`` and ``models/`` MUST never import from
    ``training/``.

    Attributes:
        balance: The SUM over layers of the load-balancing term (a per-batch statistic whose
            normalizing constant is already per-layer).
        z: The MEAN over layers of the z-loss, so ``lambda_z`` is depth-independent. docs/05 §13.6
            does not specify which; averaging is the documented choice here.
        budget: The model-level budget penalty from the precision controller, taken ONCE -- not
            summed over layers, which would silently multiply it by the depth.
    """

    balance: Tensor
    z: Tensor
    budget: Tensor


class LayerLosses(NamedTuple):
    """The two router-owned auxiliary terms of one MoE layer.

    Attributes:
        balance: The UNWEIGHTED load-balancing scalar ``E * sum_e f_e * P_e`` (docs/05 §6.2).
        z: The UNWEIGHTED z-loss ``mean(logsumexp(logits) ** 2)`` on pre-softmax logits (§13.6).

    ``budget`` is deliberately absent. The precision controller is model-level, so the training loop
    takes ``L_budget`` from :class:`~momqge.models.precision.PrecisionController` once per step.
    """

    balance: Tensor
    z: Tensor


class MoELayer(nn.Module):
    """Top-k routed experts whose per-expert precision arrives as an argument.

    Shapes: input ``[B, T, d_model]`` plus ``[E, 4]`` probabilities -> output ``[B, T, d_model]``
    plus this layer's auxiliary losses and routing telemetry.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        num_experts: int = 10,
        top_k: int = 2,
        router_hidden: int = 256,
        router_hidden_2: int = 128,
        router_input_dtype: str = "fp32",
        aggregation_precision: str = "fp16",
        ternary_eps: float = 1e-5,
        uniform_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Build the router and the homogeneous expert inventory.

        Args:
            d_model: Residual-stream width ``d``.
            d_ff: SwiGLU hidden width, identical for every expert.
            num_experts: Total routed experts ``E``.
            top_k: Experts selected per token, global across the whole inventory.
            router_hidden: Width of the router MLP's first hidden layer.
            router_hidden_2: Width of the router MLP's second hidden layer.
            router_input_dtype: Precision cast applied to the router input.
            aggregation_precision: Accumulation dtype for the weighted expert sum.
            ternary_eps: Abs-mean ternary scale floor.
            uniform_eps: Per-output-channel scale floor of the uniform grids.
            act_eps: Per-token INT8 activation scale floor.

        Raises:
            ValueError: If the expert counts are not positive or ``aggregation_precision``
                is not a recognized dtype name.
        """
        super().__init__()
        if num_experts <= 0:
            raise ValueError(f"num_experts MUST be > 0, got {num_experts}")
        if aggregation_precision not in _ACCUM_DTYPES:
            raise ValueError(
                f"aggregation_precision MUST be one of {sorted(_ACCUM_DTYPES)}, "
                f"got {aggregation_precision!r}"
            )
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.accum_dtype = _ACCUM_DTYPES[aggregation_precision]

        self.router = MLPRouter(
            self.d_model,
            num_experts,
            hidden=router_hidden,
            hidden_2=router_hidden_2,
            input_dtype=router_input_dtype,
        )
        self.experts = nn.ModuleList(
            [
                SwiGLUExpert(
                    self.d_model,
                    d_ff,
                    ternary_eps=ternary_eps,
                    uniform_eps=uniform_eps,
                    act_eps=act_eps,
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: Tensor, precision_probs: Tensor) -> Tuple[Tensor, LayerLosses, Dict[str, Tensor]]:
        """Route every token to ``top_k`` experts and aggregate the outputs.

        Args:
            x: Pre-normed activations ``[B, T, d_model]``.
            precision_probs: The controller's ``[E, 4]`` FP32 probability table, computed once per
                step by the model and passed down unchanged to every layer.

        Returns:
            ``(out, losses, metrics)``. ``out`` has the shape of ``x`` and the accumulation dtype;
            ``losses`` carries this layer's UNWEIGHTED ``balance`` and ``z`` terms; ``metrics`` holds
            detached 0-dim tensors -- ``max_violation``, ``balance`` (the uniform-load reference),
            ``balance_loss``, ``z``, ``share_high_precision`` and ``topk_gate_mean`` -- for docs/05 §9
            telemetry. They are tensors rather than floats so the model can average them on-device and
            pay for exactly one host transfer per forward.

        Raises:
            ValueError: If ``precision_probs`` does not describe this layer's expert inventory.
        """
        if precision_probs.ndim != 2 or precision_probs.size(0) != self.num_experts:
            raise ValueError(
                f"precision_probs MUST be [num_experts={self.num_experts}, 4], got "
                f"{tuple(precision_probs.shape)}"
            )
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)
        # The router returns RAW logits; softmax and the top-k happen downstream (docs/05 §13.1).
        logits = self.router(x_flat)
        routing = route(logits, self.top_k)
        balance = load_balance_loss(
            routing.router_probs, routing.topk_indices, self.num_experts, self.top_k
        )
        z = z_loss(routing.logits)

        output = torch.zeros(
            (x_flat.size(0), d), dtype=x_flat.dtype, device=x_flat.device
        )
        # Reference dispatch loop: one gather/compute/scatter per expert (docs/05 §8).
        for expert_index, expert in enumerate(self.experts):
            match = routing.topk_indices == expert_index  # [N, top_k]
            token_idx, slot_idx = match.nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            selected = x_flat.index_select(0, token_idx)
            gate = routing.topk_weights[token_idx, slot_idx].unsqueeze(-1)
            expert_out = expert(selected, precision_probs[expert_index]).to(output.dtype)
            output = output.index_add(0, token_idx, expert_out * gate.to(output.dtype))

        out = output.reshape(b, t, d).to(dtype=self.accum_dtype)
        # Telemetry stays on-device: `.item()` would synchronize the host once per value, and five
        # values x four layers is enough stalls to dominate a small step. The model bundles them and
        # transfers once (docs/04 §14.4's byte-identity rule does not cover telemetry, but the step
        # budget does).
        metrics = routing_metrics(routing, self.num_experts, self.top_k)
        with torch.no_grad():
            metrics["balance_loss"] = balance.detach().float()
            metrics["z"] = z.detach().float()
            metrics["share_high_precision"] = self._share_high_precision(
                routing, precision_probs
            )
            metrics["topk_gate_mean"] = routing.topk_weights.mean()
        return out, LayerLosses(balance=balance, z=z), metrics

    def _share_high_precision(self, routing: Routing, precision_probs: Tensor) -> Tensor:
        """Fraction of token-expert assignments that landed on an above-4-bit expert.

        Computed HERE rather than in the router, and from the probabilities passed in rather than
        from any state the router holds. v1 derived its precise-pool share inside the router from a
        hard-coded leading-index pool, which is precisely the coupling v2 removes; this preserves the
        §9 telemetry signal without giving the router a way to know or prefer a precision.

        Args:
            routing: The selection whose assignments are counted.
            precision_probs: The ``[E, 4]`` probability table.

        Returns:
            A detached 0-dim tensor in ``[0, 1]``.
        """
        with torch.no_grad():
            # Costs in the PHYSICAL convention; index order matches PRECISION_CHOICES.
            int4_or_better = precision_probs[:, 2:].sum(dim=-1) > 0.5  # [E]
            selected = int4_or_better[routing.topk_indices]
            return selected.float().mean()
