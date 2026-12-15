"""MoMQGE — Mixture of Mixed-Quantized Gated Experts: a mixed-precision MoE language model.

The design pairs a small pool of INT8 routed experts with a larger pool of ternary
(``{-1, 0, +1}``) routed experts under a single global FP16 top-2 router, with INT8
embedding and attention, and FP16 router, aggregation, and LM head (docs/README.md §3).

MoMQGE is a *proposed* architecture and evaluation protocol: no benchmark numbers are
claimed anywhere in this package. Any statement of the form "X improves Y" is a
pre-registered HYPOTHESIS that requires multi-seed controlled experiments to support
(docs/README.md status caveat, docs/08 §9).

This package root deliberately imports nothing but the configuration layer. Model,
quantization, data, training, inference, and evaluation modules live in their own
subpackages and are imported explicitly by the code that needs them.
"""

from __future__ import annotations

from momqge.config import (
    DataConfig,
    ModelConfig,
    MoEConfig,
    QuantConfig,
    RunConfig,
    TrainingConfig,
    load_config,
)

__version__ = "0.1.0"

__all__ = [
    "DataConfig",
    "ModelConfig",
    "MoEConfig",
    "QuantConfig",
    "RunConfig",
    "TrainingConfig",
    "__version__",
    "load_config",
]
