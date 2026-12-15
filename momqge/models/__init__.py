"""Model architecture for MoMGQE.

Re-exports the model builder and the building blocks so callers depend on
:mod:`momgqe.models` rather than the internal module layout. The package root deliberately
does not import model code, so ``import momgqe`` stays torch-free (docs/README.md, repo
convention): importing this package is what pulls in :mod:`torch`.

Contents:

* :func:`build_model` / :class:`MoMGQE` / :class:`TransformerBlock` — the decoder-only
  stack of docs/01 §9;
* :class:`RMSNorm` and :class:`RoPE` — the norm and positional-encoding primitives;
* :class:`CausalSelfAttention`, :class:`MoELayer`, :class:`TopKRouter`, :class:`SwiGLUExpert`
  — the sublayers.
"""

from __future__ import annotations

from momgqe.models.attention import CausalSelfAttention
from momgqe.models.experts import SwiGLUExpert
from momgqe.models.moe import MoELayer
from momgqe.models.norm import RMSNorm
from momgqe.models.rope import RoPE
from momgqe.models.router import RouterOutput, TopKRouter
from momgqe.models.transformer import MoMGQE, TransformerBlock, build_model

__all__ = [
    "CausalSelfAttention",
    "MoELayer",
    "MoMGQE",
    "RMSNorm",
    "RoPE",
    "RouterOutput",
    "SwiGLUExpert",
    "TopKRouter",
    "TransformerBlock",
    "build_model",
]
