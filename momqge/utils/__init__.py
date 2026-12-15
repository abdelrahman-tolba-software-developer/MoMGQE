"""Shared utilities for MoMQGE.

Submodules are re-exported lazily (PEP 562) so that ``import momqge.utils`` stays cheap
and does not pull in :mod:`torch` until a torch-dependent helper is actually used. This
also keeps ``momqge.config`` importable from ``momqge.utils.params`` without an import
cycle: :mod:`momqge.config.schema` imports the logger from this package.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "JsonlMetricWriter",
    "active_parameters_per_token",
    "autocast_context",
    "bit_budget",
    "count_parameters",
    "describe_hardware",
    "get_logger",
    "make_generator",
    "parameter_breakdown",
    "peak_memory_bytes",
    "reset_peak_memory",
    "resolve_device",
    "sampler_seed",
    "seed_everything",
    "setup_logging",
]

_EXPORTS: dict[str, str] = {
    "JsonlMetricWriter": "momqge.utils.logging",
    "get_logger": "momqge.utils.logging",
    "setup_logging": "momqge.utils.logging",
    "make_generator": "momqge.utils.seeding",
    "sampler_seed": "momqge.utils.seeding",
    "seed_everything": "momqge.utils.seeding",
    "autocast_context": "momqge.utils.device",
    "describe_hardware": "momqge.utils.device",
    "peak_memory_bytes": "momqge.utils.device",
    "reset_peak_memory": "momqge.utils.device",
    "resolve_device": "momqge.utils.device",
    "active_parameters_per_token": "momqge.utils.params",
    "bit_budget": "momqge.utils.params",
    "count_parameters": "momqge.utils.params",
    "parameter_breakdown": "momqge.utils.params",
}


def __getattr__(name: str) -> Any:
    """Import and return a lazily re-exported utility (PEP 562).

    Args:
        name: The attribute being looked up on this package.

    Returns:
        The requested utility object, cached in the module namespace afterwards.

    Raises:
        AttributeError: If ``name`` is not a re-exported utility.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names of this package.

    Returns:
        The sorted re-exported names.
    """
    return sorted(__all__)
