"""Rotary position embedding for MoMQGE attention (docs/01 §7.5, §9).

The manuscript does not fix a positional encoding (docs/01 §7.5); the reference design
recommends RoPE and pins it in ``default.yaml`` (``model.positional_encoding: rope``,
``model.rope_base: 10000.0``). RoPE adds no parameters and is KV-cache friendly, and it
MUST be held IDENTICAL across variants A, B, and C or the memory-matched comparison is
confounded (docs/README.md §4, recorded in default.yaml).

The rotation is applied to Q and K AFTER the INT8 Q/K projections and is computed in FP16
(docs/01 §9: "RoPE FP16 after INT8 projections"). The cos/sin tables are therefore
materialised in FP32 and cast to the query/key dtype at use time so the table itself is
never a source of FP16 rounding drift at long positions.

Convention: feature ``d`` pairs with ``d + head_dim/2`` (the "split-half" / GPT-NeoX form),
equivalent to the interleaved form up to a fixed permutation of the head channels. Since
the projection weights are learned, the choice is not observable at the model output and
only needs to be internally consistent.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["RoPE"]


class RoPE(nn.Module):
    """Precompute and apply rotary position embeddings over ``head_dim``.

    Shapes: a tensor ``[B, H, T, head_dim]`` -> the same shape, rotated by the position.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        """Build the cos/sin tables for positions ``0..max_seq_len-1``.

        Args:
            head_dim: Per-head width ``dh``. MUST be even so pairs are well defined.
            max_seq_len: Largest sequence length to cache, normally ``context_length``.
            base: The RoPE frequency base, ``model.rope_base`` (10000.0 by default).

        Raises:
            ValueError: If ``head_dim`` is not a positive even integer, or ``max_seq_len``
                or ``base`` are not positive.
        """
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim MUST be a positive even integer, got {head_dim}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len MUST be positive, got {max_seq_len}")
        if base <= 0:
            raise ValueError(f"base MUST be positive, got {base}")

        self.head_dim = int(head_dim)
        self.base = float(base)
        # half_dim distinct frequencies; inv_freq[i] = base^(-2i/head_dim).
        half = self.head_dim // 2
        exponents = torch.arange(half, dtype=torch.float32) / float(half)
        inv_freq = 1.0 / (self.base**exponents)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)  # [T, half]
        # Cache the FULL head_dim-wide cos/sin by repeating the half frequencies, matching
        # the rotate_half convention where x[:half] pairs with x[half:].
        emb = torch.cat([angles, angles], dim=-1)  # [T, head_dim]
        # Register as buffers: not parameters, but they move with .to(device)/.to(dtype) and
        # appear in state_dict so a checkpoint reproduces the exact table.
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x: Tensor, positions: Tensor | None = None) -> Tensor:
        """Rotate ``x`` by its absolute position.

        Args:
            x: Q or K tensor ``[B, H, T, head_dim]``.
            positions: Optional explicit position indices ``[T]``. When ``None`` the
                positions are ``0..T-1``, the training-time case.

        Returns:
            The rotated tensor, same shape and dtype as ``x``.
        """
        seq_len = x.size(-2)
        if positions is None:
            cos = self.cos[:seq_len]
            sin = self.sin[:seq_len]
        else:
            index = positions.to(self.cos.device)
            cos = self.cos.index_select(0, index)[:seq_len]
            sin = self.sin.index_select(0, index)[:seq_len]
        # Broadcast [T, head_dim] over [B, H, T, head_dim].
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)
        return x * cos + _rotate_half(x) * sin


def _rotate_half(x: Tensor) -> Tensor:
    """Return ``[-x2, x1]`` where ``x`` is split into halves ``[x1, x2]`` along the last axis.

    Args:
        x: Tensor ``[..., head_dim]``.

    Returns:
        The rotated tensor, same shape.
    """
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)
