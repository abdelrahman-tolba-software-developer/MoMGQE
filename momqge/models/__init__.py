"""Model architecture for MoMQGE.

Re-exports the model builder and the building blocks so callers depend on
:mod:`momqge.models` rather than the internal module layout. The package root deliberately
does not import model code, so ``import momqge`` stays torch-free (docs/README.md, repo
convention): importing this package is what pulls in :mod:`torch`.

Contents:

* :func:`build_model` / :class:`MoMQGE` / :class:`TransformerBlock` — the decoder-only
  stack of docs/01 §9;
* :class:`RMSNorm` and :class:`RoPE` — the norm and positional-encoding primitives;
* :class:`CausalSelfAttention`, :class:`MoELayer`, :class:`MLPRouter`, :class:`SwiGLUExpert`
  — the sublayers;
* :func:`route` and :class:`PrecisionController` — downstream selection and the learned
  precision controller of MoMQGE-LP (docs/05 §13, docs/04 §14).
"""

from __future__ import annotations

from momqge.models.attention import CausalSelfAttention
from momqge.models.experts import SwiGLUExpert
from momqge.models.moe import LayerLosses, LossTerms, MoELayer
from momqge.models.norm import RMSNorm
from momqge.models.precision import PrecisionController
from momqge.models.rope import RoPE
from momqge.models.routing import Routing, load_balance_loss, route, routing_metrics, z_loss
from momqge.models.router import MLPRouter
from momqge.models.transformer import MoMQGE, TransformerBlock, build_model

__all__ = [
    "CausalSelfAttention",
    "LayerLosses",
    "LossTerms",
    "MLPRouter",
    "MoELayer",
    "MoMQGE",
    "PrecisionController",
    "RMSNorm",
    "RoPE",
    "Routing",
    "SwiGLUExpert",
    "TransformerBlock",
    "build_model",
    "load_balance_loss",
    "route",
    "routing_metrics",
    "z_loss",
]
