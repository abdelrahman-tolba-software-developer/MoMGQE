"""Model architecture for MoMQGE.

Re-exports the model builder and the building blocks so callers depend on
:mod:`momqge.models` rather than the internal module layout. The package root deliberately
does not import model code, so ``import momqge`` stays torch-free (docs/README.md, repo
convention): importing this package is what pulls in :mod:`torch`.

Contents:

* :func:`build_model` / :class:`MoMQGE` / :class:`TransformerBlock` — the decoder-only
  stack of docs/01 §9;
* :class:`RMSNorm` and :class:`RoPE` — the norm and positional-encoding primitives;
* :class:`CausalSelfAttention`, :class:`MoELayer`, :class:`TopKRouter`, :class:`SwiGLUExpert`
  — the sublayers.
"""

from __future__ import annotations

from momqge.models.attention import CausalSelfAttention
from momqge.models.experts import SwiGLUExpert
from momqge.models.moe import MoELayer
from momqge.models.norm import RMSNorm
from momqge.models.rope import RoPE
from momqge.models.router import RouterOutput, TopKRouter
from momqge.models.transformer import MoMQGE, TransformerBlock, build_model

__all__ = [
    "CausalSelfAttention",
    "MoELayer",
    "MoMQGE",
    "RMSNorm",
    "RoPE",
    "RouterOutput",
    "SwiGLUExpert",
    "TopKRouter",
    "TransformerBlock",
    "build_model",
]
