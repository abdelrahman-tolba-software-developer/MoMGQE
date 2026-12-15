"""The MoMQGE-LP router: an MLP that emits raw expert logits and decides nothing else.

v2 replaces v1's single ``nn.Linear(d, E)`` gate with a three-layer MLP classifier
(docs/05 §13.1, docs/010 §4)::

    d_model -> 256 -> GELU -> 128 -> GELU -> num_experts

and, just as importantly, **stops the router from deciding anything**. Softmax, the global top-k,
the gate renormalization, the load-balancing loss and the z-loss all live downstream in
:mod:`momqge.models.routing`. Splitting them into a different module is not cosmetic: it is the
structural half of the decoupling requirement. A router that never produces probabilities has no
way to know -- or to favour -- which expert carries which precision.

Bias is deliberately ENABLED on all three linears, which is the one exception to the repo-wide
"no bias anywhere" rule (docs/01 §8.2). docs/05 §13.1's own parameter arithmetic requires it:
``99,584 weights + 394 biases = 99,978`` per layer, and 394 = 256 + 128 + E. The router is never
quantized, so the reason biases were banned -- that every parameter needs an explicit precision
rule -- does not apply here.

The MLP head runs in **FP32 with autocast disabled**. v1's router ran under autocast in FP16, but
v2's downstream terms make that unsafe: ``logsumexp`` over the logits feeds ``L_z``, and an FP16
reduction of a logits vector whose scale can reach ``sqrt(E)`` magnitudes loses the conditioning the
loss depends on. Widening a 99,978-parameter head is negligible against 3.9M expert parameters.

Parameter count at the reference geometry (``d=256``, ``E=10``): ``256*256 + 256 + 256*128 + 128 +
128*10 + 10 = 99,978`` per layer, ``399,912`` across four layers -- 39.05x v1's ``256*10 = 2,560``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["MLPRouter"]


class MLPRouter(nn.Module):
    """Three-layer MLP that maps token activations to per-expert logits.

    Shapes: input tokens ``[N, d_model]`` -> raw logits ``[N, E]``.

    The output is *not* normalized. Nothing in this class sums to one, selects a top-k, or knows
    the precision of any expert.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        *,
        hidden: int = 256,
        hidden_2: int = 128,
        input_dtype: str = "fp32",
    ) -> None:
        """Build the router MLP.

        Args:
            d_model: Residual-stream width ``d``.
            num_experts: Output width ``E``, one logit per expert.
            hidden: Width of the first hidden layer (docs/05 §13.1 fixes 256).
            hidden_2: Width of the second hidden layer (docs/05 §13.1 fixes 128).
            input_dtype: Cast applied to the input before the head, normally ``"fp32"``.

        Raises:
            ValueError: If ``num_experts`` or either hidden width is not positive.
        """
        super().__init__()
        if num_experts <= 0:
            raise ValueError(f"num_experts MUST be positive, got {num_experts}")
        if hidden <= 0 or hidden_2 <= 0:
            raise ValueError(
                f"router hidden widths MUST be positive, got {hidden} and {hidden_2}"
            )
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.hidden = int(hidden)
        self.hidden_2 = int(hidden_2)
        self.input_dtype = input_dtype
        # Named `net`, not `gate`: `gate` was the single Linear of v1, and every consumer that
        # reached for `router.gate` was reading a router that had already made a decision.
        self.net = nn.Sequential(
            nn.Linear(self.d_model, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden_2),
            nn.GELU(),
            nn.Linear(self.hidden_2, self.num_experts),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return the raw expert logits for ``x``.

        Args:
            x: Flattened token activations ``[N, d_model]``.

        Returns:
            A ``[N, E]`` FP32 tensor of unnormalized scores. Differentiable end to end; this is the
            only tensor the router exposes, so ``L_z`` (which needs pre-softmax logits) and the
            softmax/top-k (which need to happen downstream) both receive exactly what they require
            from one return value, with no stateful side channel on the module.
        """
        gate_in = x.to(_dtype_from_name(self.input_dtype, x.device))
        with torch.autocast(device_type=gate_in.device.type, enabled=False):
            return self.net(gate_in.float())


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
