"""The MoMQGE mixture-of-experts sublayer (docs/05 §5, §8).

A layer owns one :class:`~momqge.models.router.TopKRouter` and the full expert inventory:
``moe.precise_experts`` INT8 experts (indices ``0 .. precise_experts-1``) followed by
``moe.ternary_experts`` ternary experts. The router chooses ``moe.top_k`` experts per token
globally across BOTH pools.

Dispatch follows the reference Python loop of docs/05 §8: for each expert, collect the
tokens that selected it, run only those tokens through that expert, and scatter-add the
gate-weighted result back into the output. This is the baseline on purpose:

* NO capacity factor and NO token dropping — every token is processed by each of its
  selected experts (``moe.capacity_factor`` is ``None``);
* every expert consumes and emits the SAME common output dtype, so INT8 and ternary experts
  are interchangeable in the reduction (docs/05 §8.6 dispatcher contract);
* the aggregation is carried out in the FP16 accumulation precision
  (``moe.aggregation_precision``) before the result is added back into the residual stream.

The loop is compute-bound and not an efficient all-toall, but it is the exact, inspectable
semantics the paper's protocol describes; a fused/token-sorted dispatcher is a later
optimization, not a behavior change.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from momqge.models.experts import SwiGLUExpert
from momqge.models.router import TopKRouter

__all__ = ["MoELayer"]

_ACCUM_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class MoELayer(nn.Module):
    """Top-k routed experts over a mixed INT8 + ternary pool.

    Shapes: input ``[B, T, d_model]`` -> output ``[B, T, d_model]`` plus the auxiliary
    load-balancing loss and routing telemetry for this layer.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        precise_experts: int = 2,
        ternary_experts: int = 8,
        top_k: int = 2,
        router_input_dtype: str = "fp32",
        aggregation_precision: str = "fp16",
        ternary_eps: float = 1e-5,
        int8_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Build the router and the two expert pools.

        Args:
            d_model: Residual-stream width ``d``.
            d_ff: SwiGLU hidden width, identical for both pools.
            precise_experts: Number of INT8 experts (leading indices).
            ternary_experts: Number of ternary experts (trailing indices).
            top_k: Experts selected per token, global across both pools.
            router_input_dtype: Precision cast applied to the router input.
            aggregation_precision: Accumulation dtype for the weighted expert sum.
            ternary_eps: Abs-mean ternary scale floor (ternary pool).
            int8_eps: Per-output-channel INT8 weight scale floor (INT8 pool).
            act_eps: Per-token INT8 activation scale floor (both pools).

        Raises:
            ValueError: If the expert counts are not positive or ``aggregation_precision``
                is not a recognized dtype name.
        """
        super().__init__()
        if precise_experts < 0 or ternary_experts <= 0:
            raise ValueError(
                "precise_experts MUST be >= 0 and ternary_experts MUST be > 0, got "
                f"{precise_experts} and {ternary_experts}"
            )
        if aggregation_precision not in _ACCUM_DTYPES:
            raise ValueError(
                f"aggregation_precision MUST be one of {sorted(_ACCUM_DTYPES)}, "
                f"got {aggregation_precision!r}"
            )
        num_experts = precise_experts + ternary_experts
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.precise_experts = int(precise_experts)
        self.top_k = int(top_k)
        self.accum_dtype = _ACCUM_DTYPES[aggregation_precision]

        self.router = TopKRouter(
            self.d_model,
            num_experts,
            top_k,
            precise_experts=self.precise_experts,
            input_dtype=router_input_dtype,
        )
        experts = []
        for index in range(num_experts):
            pool = "int8" if index < self.precise_experts else "ternary"
            experts.append(
                SwiGLUExpert(
                    self.d_model,
                    d_ff,
                    pool,
                    ternary_eps=ternary_eps,
                    int8_eps=int8_eps,
                    act_eps=act_eps,
                )
            )
        self.experts = nn.ModuleList(experts)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, float]]:
        """Route every token to ``top_k`` experts and aggregate the outputs.

        Args:
            x: Pre-normed activations ``[B, T, d_model]``.

        Returns:
            ``(out, aux_loss, metrics)``. ``out`` has the shape of ``x`` and the accumulation
            dtype; ``aux_loss`` is this layer's UNWEIGHTED load-balancing scalar; ``metrics``
            carries ``share_precise`` and ``max_violation`` for docs/05 §9 telemetry.
        """
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)
        routing = self.router(x_flat)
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
            expert_out = expert(selected).to(output.dtype)
            output = output.index_add(0, token_idx, expert_out * gate.to(output.dtype))

        out = output.reshape(b, t, d).to(dtype=self.accum_dtype)
        return out, routing.aux_loss, routing.metrics
