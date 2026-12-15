"""SwiGLU experts for both precision pools of the MoMGQE MoE (docs/01 §9).

An expert is the bias-free SwiGLU feedforward

``Expert(x) = W_down( SiLU(W_gate x) * (W_up x) )``

with ``W_gate, W_up`` of shape ``[d_ff, d_model]`` and ``W_down`` of shape
``[d_model, d_ff]``. For the reference geometry (``d=256``, ``d_ff=512``) that is exactly
``3 * d * d_ff = 393,216`` parameters per expert (docs/01 §10), identical for both pools so
the ONLY difference between an INT8 and a ternary expert is the weight quantizer
(docs/01 §8.3).

``precision`` selects the quantizer of all three matrices:

* ``"int8"``  -> :class:`~momgqe.quantization.layers.Int8Linear` (per-output-channel INT8
  weights, per-token INT8 activations) for the precise pool;
* ``"ternary"`` -> :class:`~momgqe.quantization.layers.BitLinear` (abs-mean per-tensor
  ternary weights, per-token INT8 activations) for the ternary pool.

Bias is rejected everywhere (docs/01 §8.2): the quantized layers already refuse ``bias=True``.
"""

from __future__ import annotations

from typing import Literal

from torch import Tensor, nn

from momgqe.quantization.layers import BitLinear, Int8Linear

__all__ = ["SwiGLUExpert", "EXPERT_PARAM_PRECISIONS"]

EXPERT_PARAM_PRECISIONS = Literal["int8", "ternary"]


class SwiGLUExpert(nn.Module):
    """A single bias-free SwiGLU feedforward expert at one fixed weight precision.

    Shapes: input ``[N, d_model]`` -> output ``[N, d_model]``.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        precision: EXPERT_PARAM_PRECISIONS,
        *,
        ternary_eps: float = 1e-5,
        int8_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Build the gate/up/down projections at the requested precision.

        Args:
            d_model: Residual-stream width ``d``.
            d_ff: SwiGLU hidden width; the SAME value is used for both pools.
            precision: ``"int8"`` for the precise pool, ``"ternary"`` for the ternary pool.
            ternary_eps: Abs-mean ternary scale floor (ternary pool).
            int8_eps: Per-output-channel INT8 weight scale floor (INT8 pool).
            act_eps: Per-token INT8 activation scale floor (both pools).

        Raises:
            ValueError: If ``precision`` is not one of the supported pools.
        """
        super().__init__()
        if precision not in ("int8", "ternary"):
            raise ValueError(
                f"precision MUST be 'int8' or 'ternary', got {precision!r}"
            )
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"d_model and d_ff MUST be positive, got {d_model}, {d_ff}")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.precision = precision

        def _linear(in_features: int, out_features: int) -> nn.Module:
            if precision == "int8":
                return Int8Linear(
                    in_features, out_features, bias=False, weight_eps=int8_eps, act_eps=act_eps
                )
            return BitLinear(
                in_features, out_features, bias=False, ternary_eps=ternary_eps, act_eps=act_eps
            )

        self.gate = _linear(self.d_model, self.d_ff)
        self.up = _linear(self.d_model, self.d_ff)
        self.down = _linear(self.d_ff, self.d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SwiGLU feedforward.

        Args:
            x: Token activations ``[N, d_model]`` for the subset routed to this expert.

        Returns:
            The expert output ``[N, d_model]``, matching the input dtype contract.
        """
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))
