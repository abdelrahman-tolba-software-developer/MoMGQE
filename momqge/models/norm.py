"""Root-mean-square layer normalization for MoMQGE (docs/01 §9, §11.3).

RMSNorm drops the mean-centering and the bias of LayerNorm and keeps only the rescaling by
the root-mean-square. For MoMQGE this matters because every parameter needs an explicit
precision rule (docs/01 §8.2): the gain is a single 1-D vector, so it lands in the
no-weight-decay optimizer group, and there is no bias to special-case.

Two numerical rules from the specification are enforced here:

* the variance reduction is computed in FP32 even when the incoming activations are FP16,
  so a sum of ``d`` squares does not lose precision to the FP16 dynamic range
  (docs/01 §9 "RMSNorm FP32-reduction/FP16-out");
* the epsilon is added INSIDE the square root, ``rsqrt(mean(x^2) + eps)``, not outside it
  (docs/01 §11.3). This keeps the operator finite for an all-zero input row.

The gain is initialized to ones: RMSNorm has no affine shift, and a ones-init leaves the
block behaving like identity at step 0 up to the normalization, which is what the
precision-variant ablation needs (docs/03 §10.3 requires identical initialization across
variants A, B, and C).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["RMSNorm"]


class RMSNorm(nn.Module):
    """Pre-norm RMS normalization with an FP32 reduction and a learnable gain.

    Shapes: input ``[..., dim]`` -> output ``[..., dim]``, the same dtype as the input.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """Create an RMSNorm over the last dimension of width ``dim``.

        Args:
            dim: The normalized feature width ``d``.
            eps: Floor added inside the square root. MUST be positive; ``1e-5`` is the
                documented choice (docs/01 leaves it unspecified, default.yaml pins it).

        Raises:
            ValueError: If ``dim`` is not positive or ``eps`` is not positive.
        """
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim MUST be positive, got {dim}")
        if eps <= 0:
            raise ValueError(f"eps MUST be positive (it is added inside the sqrt), got {eps}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` and apply the gain.

        Args:
            x: Activations ``[..., dim]`` in any float dtype.

        Returns:
            ``x * rsqrt(mean(x^2, -1) + eps) * gain``, cast back to ``x.dtype`` so the
            downstream INT8 projection sees the FP16 activations autocast produces.
        """
        # Widen to FP32 for the reduction only; the multiply by the gain and the cast back
        # keep the residual-stream dtype contract intact.
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)

    def extra_repr(self) -> str:
        """Return a compact ``repr`` recording the geometry.

        Returns:
            A string with ``dim`` and ``eps``.
        """
        return f"dim={self.dim}, eps={self.eps}"
