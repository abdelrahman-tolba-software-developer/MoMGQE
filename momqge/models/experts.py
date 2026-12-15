"""SwiGLU experts of a single homogeneous inventory (docs/01 §9, docs/05 §13.2).

An expert is the bias-free SwiGLU feedforward

``Expert(x) = W_down( SiLU(W_gate x) * (W_up x) )``

with ``W_gate, W_up`` of shape ``[d_ff, d_model]`` and ``W_down`` of shape ``[d_model, d_ff]``. For
the reference geometry (``d=256``, ``d_ff=512``) that is exactly ``3 * d * d_ff = 393,216``
parameters per expert (docs/01 §10).

v2 removes the two precision pools. Every expert is built from the same three
:class:`~momqge.quantization.layers.PrecisionLinear` layers and they are structurally identical;
what distinguishes them is a ``probs`` row supplied **at call time**, not a constructor argument.
That inversion is the whole architecture change: in v1 ``SwiGLUExpert(d, ff, "int8")`` baked the
precision into the module graph at construction, which made a soft mixture ``sum_b P(b|e) Q_b(W)``
unrepresentable. Here precision is an argument, so the same weights can be ternary this step and
8-bit the next, and the controller's decision is differentiable end to end.

Bias is rejected everywhere (docs/01 §8.2) -- in the experts, unlike the router.
"""

from __future__ import annotations

from torch import Tensor, nn

from momqge.quantization.layers import PrecisionLinear

__all__ = ["SwiGLUExpert"]


class SwiGLUExpert(nn.Module):
    """A single bias-free SwiGLU feedforward expert whose precision is chosen per forward pass.

    Shapes: input ``[N, d_model]`` -> output ``[N, d_model]``.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        ternary_eps: float = 1e-5,
        uniform_eps: float = 1e-8,
        act_eps: float = 1e-8,
    ) -> None:
        """Build the gate/up/down projections.

        Args:
            d_model: Residual-stream width ``d``.
            d_ff: SwiGLU hidden width.
            ternary_eps: Abs-mean ternary scale floor.
            uniform_eps: Per-output-channel scale floor of the int2/int4/int8 grids.
            act_eps: Per-token INT8 activation scale floor.

        Raises:
            ValueError: If ``d_model`` or ``d_ff`` is not positive.
        """
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"d_model and d_ff MUST be positive, got {d_model}, {d_ff}")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)

        def _linear(in_features: int, out_features: int) -> PrecisionLinear:
            return PrecisionLinear(
                in_features,
                out_features,
                bias=False,
                ternary_eps=ternary_eps,
                uniform_eps=uniform_eps,
                act_eps=act_eps,
            )

        self.gate = _linear(self.d_model, self.d_ff)
        self.up = _linear(self.d_model, self.d_ff)
        self.down = _linear(self.d_ff, self.d_model)

    def forward(self, x: Tensor, probs: Tensor) -> Tensor:
        """Apply the SwiGLU feedforward at the precision distribution ``probs``.

        Args:
            x: Token activations ``[N, d_model]`` for the subset routed to this expert.
            probs: This expert's precision row ``[4]``, FP32, from
                :meth:`momqge.models.precision.PrecisionController.probabilities`. The SAME row is
                used for all three matrices: precision is a property of the expert, so splitting it
                per matrix would be a different, unaccounted-for design.

        Returns:
            The expert output ``[N, d_model]``, matching the input dtype contract.
        """
        return self.down(nn.functional.silu(self.gate(x, probs)) * self.up(x, probs), probs)
