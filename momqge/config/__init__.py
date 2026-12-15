"""Configuration package for MoMQGE.

Re-exports the schema dataclasses, the variant resolver, and the YAML loader so that
callers can depend on :mod:`momqge.config` without knowing the module layout.
"""

from __future__ import annotations

from momqge.config.loader import apply_overrides, config_from_dict, load_config, save_config
from momqge.config.schema import (
    AmpDtype,
    DataConfig,
    LossScalingConfig,
    ModelConfig,
    MoEConfig,
    OptimConfig,
    PositionalEncoding,
    Precision,
    QuantConfig,
    RunConfig,
    ScheduleConfig,
    TrainingConfig,
    Variant,
    resolve_variant,
)

__all__ = [
    "AmpDtype",
    "DataConfig",
    "LossScalingConfig",
    "ModelConfig",
    "MoEConfig",
    "OptimConfig",
    "PositionalEncoding",
    "Precision",
    "QuantConfig",
    "RunConfig",
    "ScheduleConfig",
    "TrainingConfig",
    "Variant",
    "apply_overrides",
    "config_from_dict",
    "load_config",
    "resolve_variant",
    "save_config",
]
