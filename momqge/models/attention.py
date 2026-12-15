"""Causal multi-head self-attention for MoMQGE (docs/01 §9).

The block is pre-norm: the caller normalizes before entering :meth:`CausalSelfAttention.
forward`. Inside, the four projections follow the mixed-precision map of docs/01 §9:

* Q, K, V, O are INT8 fake-quantized (per-output-channel weights, per-token activations)
  via :class:`~momqge.quantization.layers.Int8Linear` when ``quantize_attention`` is set,
  and plain FP ``nn.Linear`` otherwise (variant B keeps the same geometry but a different
  expert precision; the attention path is identical across variants so only the expert
  pool is confounded);
* RoPE is applied to Q and K AFTER the INT8 projections, in FP16 (docs/01 §9);
* the score matmul, the causal mask, the softmax, and the value-weighted sum are NOT
  quantized. The softmax is computed in FP32 for a stable reduction and cast back to the
  activation dtype, matching "scores/softmax FP16/FP32 unquantized".

No bias is used anywhere (docs/01 §8.2). The reference config uses ``d_model=256`` and
``n_heads=4`` so ``head_dim=64``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from momqge.models.rope import RoPE
from momqge.quantization.layers import Int8Linear

__all__ = ["CausalSelfAttention"]


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with INT8 projections and RoPE.

    Shapes: input ``[B, T, d_model]`` -> output ``[B, T, d_model]``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        quantize: bool = True,
        weight_eps: float = 1e-8,
        act_eps: float = 1e-8,
        rope: RoPE | None = None,
    ) -> None:
        """Build the Q/K/V/O projections.

        Args:
            d_model: Residual-stream width ``d``. Divisible by ``n_heads``.
            n_heads: Number of attention heads ``h``; ``head_dim = d // h``.
            quantize: When ``True`` use INT8 fake-quantized projections; when ``False`` use
                plain FP ``nn.Linear`` (``quantization.quantize_attention``).
            weight_eps: Per-output-channel INT8 weight scale floor (INT8 projections only).
            act_eps: Per-token INT8 activation scale floor (INT8 projections only).
            rope: Shared :class:`~momqge.models.rope.RoPE` table, or ``None`` to disable
                rotation (``model.positional_encoding`` is ``"none"``).

        Raises:
            ValueError: If ``d_model`` is not divisible by ``n_heads``, or ``n_heads`` is
                not positive.
        """
        super().__init__()
        if n_heads <= 0:
            raise ValueError(f"n_heads MUST be positive, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model MUST be divisible by n_heads, got d_model={d_model}, n_heads={n_heads}"
            )
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.quantize = bool(quantize)
        self.rope = rope

        def _proj(out_features: int) -> nn.Module:
            if self.quantize:
                return Int8Linear(
                    self.d_model, out_features, bias=False, weight_eps=weight_eps, act_eps=act_eps
                )
            return nn.Linear(self.d_model, out_features, bias=False)

        self.q_proj = _proj(self.d_model)
        self.k_proj = _proj(self.d_model)
        self.v_proj = _proj(self.d_model)
        self.o_proj = _proj(self.d_model)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Run causal self-attention over ``x``.

        Args:
            x: Pre-normed activations ``[B, T, d_model]``.
            attention_mask: Optional additive float mask ``[B, 1, T, T]`` (0 = keep, ``-inf``
                = block). When ``None`` the standard causal (lower-triangular) mask is used.

        Returns:
            The attention output ``[B, T, d_model]``, the input to the residual add.
        """
        b, t, _ = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        # Scores and the weighted sum run under autocast (FP16); the softmax reduction is
        # done in FP32 and NOT quantized (docs/01 §9).
        scores = (q @ k.transpose(-2, -1)) * self.scale
        mask = attention_mask if attention_mask is not None else _causal_mask(t, x.device)
        scores = scores + mask.to(dtype=scores.dtype)
        weights = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        context = weights @ v
        context = context.transpose(1, 2).reshape(b, t, self.d_model)
        return self.o_proj(context)

    def _split_heads(self, tensor: Tensor) -> Tensor:
        """Reshape ``[B, T, d_model]`` into ``[B, H, T, head_dim]``.

        Args:
            tensor: A projection output ``[B, T, d_model]``.

        Returns:
            The head-split tensor ``[B, H, T, head_dim]``.
        """
        b, t, _ = tensor.shape
        return tensor.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)


def _causal_mask(seq_len: int, device: torch.device) -> Tensor:
    """Return an additive lower-triangular causal mask.

    Args:
        seq_len: The sequence length ``T``.
        device: The device to build the mask on.

    Returns:
        A ``[1, 1, T, T]`` float tensor that is ``0`` on and below the diagonal and
        ``-inf`` strictly above it, so position ``i`` attends only to ``<= i``.
    """
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.view(1, 1, seq_len, seq_len)
